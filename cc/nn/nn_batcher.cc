#include "cc/nn/nn_batcher.h"

#include <algorithm>
#include <utility>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/time/time.h"

namespace nn {

// ----------------------------------------------------------------- Batcher

Batcher::Batcher(int num_threads, std::unique_ptr<Engine> engine,
                 std::unique_ptr<Waker> waker)
    : num_threads_(num_threads),
      engine_(std::move(engine)),
      waker_(std::move(waker)),
      num_registered_threads_(num_threads),
      threads_(num_threads) {}

Batcher::~Batcher() { Stop(); }

void Batcher::Start() {
  if (num_threads_ > 1) {
    infer_thread_ = std::thread(&Batcher::InferLoop, this);
  }
}

void Batcher::Stop() {
  {
    absl::MutexLock l(&mu_);
    running_.store(false, std::memory_order_release);
  }
  if (infer_thread_.joinable()) {
    infer_thread_.join();
  }
}

void Batcher::Wait(int thread_id) {
  waker_->Wait(threads_[thread_id].res_ready, mu_);
}

void Batcher::RegisterThread(int thread_id) {
  absl::MutexLock l(&mu_);
  ThreadInfo& thread = threads_[thread_id];
  if (thread.registered) {
    LOG(WARNING) << "Thread " << thread_id << " already registered.";
    return;
  }

  thread.registered = true;
  thread.loaded = false;
  ++num_registered_threads_;
}

void Batcher::UnregisterThread(int thread_id) {
  absl::MutexLock l(&mu_);
  ThreadInfo& thread = threads_[thread_id];
  if (!thread.registered) {
    LOG(WARNING) << "Thread " << thread_id << " already unregistered.";
    return;
  }

  --num_registered_threads_;
  thread.registered = false;
}

// ------------------------------------------------------- RoundBasedBatcher

RoundBasedBatcher::RoundBasedBatcher(int num_threads,
                                     std::unique_ptr<Engine> engine,
                                     std::unique_ptr<Waker> waker,
                                     int64_t timeout, bool explicit_signal,
                                     int num_shared_search_tasks)
    : Batcher(num_threads, std::move(engine), std::move(waker)),
      timeout_(timeout),
      explicit_signal_(explicit_signal),
      num_shared_search_tasks_(num_shared_search_tasks),
      res_cached_(num_threads, false) {}

RoundBasedBatcher::~RoundBasedBatcher() {
  Stop();
  if (runs_ > 0) {
    LOG(INFO) << "NNInterface: " << rows_ << " rows in " << runs_
              << " engine runs (batch " << num_threads_ << "), mean rows "
              << static_cast<double>(rows_) / runs_ << ", " << timeout_runs_
              << " runs fired on the timeout";
  }
}

void RoundBasedBatcher::Load(int thread_id, const GoFeatures& features,
                             bool /*wants_ownership*/) {
  engine_->LoadBatch(thread_id, features);
  absl::MutexLock l(&mu_);
  ThreadInfo& thread = threads_[thread_id];
  thread.loaded = true;
  thread.res_ready.store(false, std::memory_order_relaxed);
  res_cached_[thread_id] = false;
}

void RoundBasedBatcher::Wait(int thread_id) {
  ThreadInfo& thread = threads_[thread_id];
  if (num_threads_ == 1 && thread.loaded) {
    // No inference thread: run this thread's row now.
    engine_->RunInference(1);
    thread.loaded = false;
    thread.res_ready.store(true, std::memory_order_release);
    return;
  }
  Batcher::Wait(thread_id);
}

void RoundBasedBatcher::GetResult(int thread_id, NNInferResult& result) {
  engine_->GetBatch(thread_id, result);
  // Clear res_ready without the lock. Safe because:
  // - engine_->GetBatch() completes before this store (release ordering).
  // - Infer() checks res_ready with acquire ordering before RunInference().
  // - So if infer sees false, GetBatch has already consumed the engine
  // buffer.
  threads_[thread_id].res_ready.store(false, std::memory_order_release);
}

void RoundBasedBatcher::GetOwnership(
    int thread_id, std::array<float, constants::kNumBoardLocs>& own) {
  engine_->GetOwnership(thread_id, own);
}

void RoundBasedBatcher::SetCached(int thread_id, bool cached) {
  absl::MutexLock l(&mu_);
  res_cached_[thread_id] = cached;
}

void RoundBasedBatcher::SignalReadyForInference() {
  {
    absl::MutexLock l(&mu_);
    ++num_signaled_search_tasks_;
  }
  if (num_threads_ == 1) {
    Infer();  // No inference thread; run synchronously.
  }
}

void RoundBasedBatcher::UnregisterSearchTask() {
  absl::MutexLock l(&mu_);
  ++num_exited_search_tasks_;
}

void RoundBasedBatcher::InferLoop() {
  while (running()) {
    Infer();
  }
}

bool RoundBasedBatcher::ShouldInfer() const {
  if (!running()) {
    return true;
  }

  if (explicit_signal_) {
    const int remaining = num_shared_search_tasks_ - num_exited_search_tasks_;
    if (remaining <= 0) return false;  // All tasks done; wait for destructor.
    return num_signaled_search_tasks_ == remaining;
  }

  // Only return true if at least one leaf evaluation is pending.
  bool exists_pending = false;
  for (int thread_id = 0; thread_id < threads_.size(); ++thread_id) {
    const ThreadInfo& thread = threads_[thread_id];
    if (!thread.registered) continue;
    if (!res_cached_[thread_id] && !thread.loaded) {
      return false;
    }

    if (!res_cached_[thread_id]) exists_pending = true;
  }

  return exists_pending;
}

void RoundBasedBatcher::Infer() {
  // Owns the mu_ hold for the rest of this function: resets the signal count
  // and *then* releases the lock. The reset must land inside the same
  // uninterrupted hold as the ShouldInfer() predicate check -- otherwise a
  // worker's ++num_signaled_search_tasks_ (taken under mu_) can slip between
  // the check and the reset and be lost. Only one signal is sent per search
  // round, so a lost one strands every worker waiting on inference, and the
  // GTP client passes an effectively infinite timeout, making that permanent.
  struct RAIIFlagReset {
    RoundBasedBatcher* self = nullptr;
    absl::Mutex* mu = nullptr;
    RAIIFlagReset() = delete;
    RAIIFlagReset(RoundBasedBatcher* self, absl::Mutex* mu)
        : self(self), mu(mu) {};
    ~RAIIFlagReset() {
      self->num_signaled_search_tasks_ = 0;
      mu->Unlock();
    }
  };
  // Always use a timeout (both kAuto and kExplicit).
  //
  // kExplicit would otherwise deadlock in eval: cur_nn is shared by 16 games
  // where cur plays black and 16 where cur plays white, so at most half the
  // games signal per ply and ShouldInfer() (which requires all tasks to signal)
  // never returns true.
  //
  // With the timeout, inference fires with whatever is loaded. Correctness is
  // preserved because:
  //   1. LoadEntry() sets `loaded` before SignalReadyForInference().
  //   2. Infer() only sets res_ready for slots with `loaded` = true, so
  //      workers whose LoadEntry hasn't run yet are skipped and wait for the
  //      next inference cycle.
  //   3. FetchEntry() blocks on res_ready, so it reads GetBatch(task_offset +
  //      worker_id) only after that exact slot's data was processed — the
  //      queue/fetch pairing is never violated.
  //   4. SearchTask's Barrier 1 (descent_remaining==0 && pending==0) still
  //      sequences correctly even if a game's workers are split across two
  //      inference cycles: the barrier only opens once every worker has both
  //      finished descending (LoadEntry called) and fetched its eval result.
  bool timed_out = false;
  if (timeout_ > 0) {
    timed_out = !mu_.LockWhenWithTimeout(
        absl::Condition(this, &RoundBasedBatcher::ShouldInfer),
        absl::Microseconds(timeout_));
  } else {
    mu_.LockWhen(absl::Condition(this, &RoundBasedBatcher::ShouldInfer));
  }

  RAIIFlagReset r(this, &mu_);
  if (num_registered_threads_ == 0) {
    return;
  }

  // Do not run inference if any thread still has an unread result: running
  // RunInference() would overwrite the engine output buffer before the worker
  // calls GetBatch(). Apply to both kAuto and kExplicit.
  for (const ThreadInfo& thread : threads_) {
    if (thread.res_ready.load(std::memory_order_acquire)) {
      return;
    }
  }

  // Timeout may fire before any leaf has been loaded. Skip rather than running
  // the engine on stale input slots (the outputs would be discarded anyway
  // since `loaded` would be false for every slot).
  bool any_loaded = false;
  for (const ThreadInfo& thread : threads_) {
    if (thread.loaded) {
      any_loaded = true;
      break;
    }
  }
  if (!any_loaded) {
    return;
  }

  // Run Inference.
  engine_->RunInference(num_threads_);
  ++runs_;
  timeout_runs_ += timed_out;
  for (const ThreadInfo& thread : threads_) {
    rows_ += thread.registered && thread.loaded;
  }
  for (int thread_id = 0; thread_id < num_threads_; ++thread_id) {
    ThreadInfo& thread = threads_[thread_id];
    if (thread.registered && thread.loaded) {
      // If we do not check `thread.loaded` before clearing input, the
      // following sequence of events is possible:
      // - worker_thread fills their NN Input.
      // - infer_thread acquires lock via timeout.
      // - infer_thread runs inference.
      // - worker_thread acquires lock.
      // - worker_thread marks `thread.loaded = true`.
      // - infer_thread acquires lock and runs inference. The input is empty, so
      //   inference gives back bogus data.
      thread.res_ready.store(true, std::memory_order_release);
      thread.loaded = false;
    }
    res_cached_[thread_id] = false;
  }

  // Notify all waiting workers. mu_ is still held here; MutexWaker is a no-op
  // (unlock below triggers Await re-evaluation); GenCounterWaker bumps the
  // generation counter and calls notify_all() — one FUTEX_WAKE for all.
  waker_->NotifyAll();
}

// -------------------------------------------------------- RoundFreeBatcher

RoundFreeBatcher::RoundFreeBatcher(int num_threads,
                                   std::unique_ptr<Engine> engine,
                                   std::unique_ptr<Waker> waker,
                                   int engine_batch, int64_t timeout)
    : Batcher(num_threads, std::move(engine), std::move(waker)),
      engine_batch_(engine_batch),
      timeout_(timeout),
      rows_(num_threads) {
  CHECK(num_threads_ > 1) << "round-free NNInterface needs > 1 thread, got "
                          << num_threads_;
  CHECK(engine_batch >= 1 && engine_batch <= num_threads_)
      << "round-free NNInterface needs 1 <= engine_batch <= num_threads, got "
      << engine_batch << " / " << num_threads_;
}

RoundFreeBatcher::~RoundFreeBatcher() {
  Stop();
  if (batches_ > 0) {
    LOG(INFO) << "Round-free NNInterface: " << num_rows_ << " rows in "
              << batches_ << " engine runs, mean batch "
              << static_cast<double>(num_rows_) / batches_ << ", "
              << timeout_runs_ << " runs fired on the timeout";
  }
}

void RoundFreeBatcher::Load(int thread_id, const GoFeatures& features,
                            bool wants_ownership) {
  Row& row = rows_[thread_id];
  row.staged = features;
  row.wants_ownership = wants_ownership;
  absl::MutexLock l(&mu_);
  ThreadInfo& thread = threads_[thread_id];
  thread.loaded = true;
  thread.res_ready.store(false, std::memory_order_relaxed);
  queue_.push_back(thread_id);
}

void RoundFreeBatcher::GetResult(int thread_id, NNInferResult& result) {
  result = rows_[thread_id].result;
  threads_[thread_id].res_ready.store(false, std::memory_order_release);
}

void RoundFreeBatcher::GetOwnership(
    int thread_id, std::array<float, constants::kNumBoardLocs>& own) {
  own = rows_[thread_id].ownership;
  threads_[thread_id].res_ready.store(false, std::memory_order_release);
}

void RoundFreeBatcher::InferLoop() {
  while (running() || HasInFlight()) {
    Step();
  }
}

void RoundFreeBatcher::Step() {
  const Batch batch = Gather(/*num_in_flight=*/0);
  if (batch.empty()) return;
  LoadRows(batch);
  engine_->RunInference(static_cast<int>(batch.size()));
  CopyOut(batch);
  Wake(batch);
}

// Something to do: rows to gather, or a batch in flight to finish (whose
// threads cannot queue until it does, so waiting for rows could deadlock).
bool RoundFreeBatcher::CanGather() const {
  return !running() || !queue_.empty() || num_in_flight_ > 0;
}

// A full batch, or every thread that can queue a row has: threads with a row
// in flight are waiting on it, and every other registered thread is queued.
bool RoundFreeBatcher::BatchFull() const {
  const int queued = static_cast<int>(queue_.size());
  return !running() || queued >= engine_batch_ ||
         queued + num_in_flight_ >= num_registered_threads_;
}

RoundFreeBatcher::Batch RoundFreeBatcher::Gather(int num_in_flight) {
  mu_.Lock();
  num_in_flight_ = num_in_flight;
  mu_.Await(absl::Condition(this, &RoundFreeBatcher::CanGather));
  if (timeout_ > 0 && !BatchFull()) {
    timeout_runs_ += !mu_.AwaitWithTimeout(
        absl::Condition(this, &RoundFreeBatcher::BatchFull),
        absl::Microseconds(timeout_));
  }
  // Once stopped, nothing new is launched: queued rows are left (their
  // threads have exited by then) and only the in-flight batch finishes.
  Batch batch;
  if (running()) {
    while (!queue_.empty() && static_cast<int>(batch.size()) < engine_batch_) {
      batch.push_back(queue_.front());
      queue_.pop_front();
    }
  }
  mu_.Unlock();
  return batch;
}

void RoundFreeBatcher::LoadRows(const Batch& batch) {
  for (int i = 0; i < static_cast<int>(batch.size()); ++i) {
    engine_->LoadBatch(i, rows_[batch[i]].staged);
  }
  num_rows_ += batch.size();
  ++batches_;
}

void RoundFreeBatcher::CopyOut(const Batch& batch) {
  for (int i = 0; i < static_cast<int>(batch.size()); ++i) {
    Row& row = rows_[batch[i]];
    engine_->GetBatch(i, row.result);
    if (row.wants_ownership) engine_->GetOwnership(i, row.ownership);
  }
}

void RoundFreeBatcher::Wake(const Batch& batch) {
  absl::MutexLock l(&mu_);
  for (const int t : batch) {
    ThreadInfo& thread = threads_[t];
    thread.loaded = false;
    thread.res_ready.store(true, std::memory_order_release);
  }
  waker_->NotifyAll();
}

// -------------------------------------------------------- PipelinedBatcher

PipelinedBatcher::PipelinedBatcher(int num_threads,
                                   std::unique_ptr<Engine> engine,
                                   std::unique_ptr<Waker> waker,
                                   int engine_batch, int64_t timeout)
    : RoundFreeBatcher(num_threads, std::move(engine), std::move(waker),
                       engine_batch, timeout) {
  CHECK(engine_->SupportsPipelining())
      << "pipelined NNInterface needs an engine that supports pipelining "
         "(static TRT engine)";
}

PipelinedBatcher::~PipelinedBatcher() {
  Stop();
  if (batches_ > 0) {
    LOG(INFO) << "Pipelined NNInterface: " << overlapped_launches_ << " of "
              << batches_ << " engine runs launched with a batch in flight";
  }
}

// On entry, in_flight_ (if non-empty) is a batch whose compute and output
// copy are queued on the engine's stream. All engine work is on one stream,
// so it runs in the order queued here.
void PipelinedBatcher::Step() {
  // Gather the next batch while the in-flight one runs.
  Batch next = Gather(static_cast<int>(in_flight_.size()));
  if (next.empty()) {
    // Stopping, or nothing queued within the timeout.
    FinishInFlight();
    return;
  }
  if (!in_flight_.empty()) {
    // The host input buffer is free once the in-flight batch's input copy is
    // done; queue the next batch's input copy and compute behind it, then
    // finish the in-flight batch while the next one runs.
    engine_->WaitInputsConsumed();
    LoadRows(next);
    engine_->LaunchInference(static_cast<int>(next.size()));
    ++overlapped_launches_;
    FinishInFlight();
  } else {
    LoadRows(next);
    engine_->LaunchInference(static_cast<int>(next.size()));
  }
  // The host output buffer has been read: queue the next output copy.
  engine_->LaunchOutputCopy();
  in_flight_ = std::move(next);
}

void PipelinedBatcher::FinishInFlight() {
  if (in_flight_.empty()) return;
  engine_->WaitOutputs();
  CopyOut(in_flight_);
  Wake(in_flight_);
  in_flight_.clear();
}

}  // namespace nn
