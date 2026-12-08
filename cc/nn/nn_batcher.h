#ifndef NN_NN_BATCHER_H_
#define NN_NN_BATCHER_H_

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <thread>
#include <vector>

#include "absl/container/inlined_vector.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "cc/constants/constants.h"
#include "cc/nn/engine/engine.h"
#include "cc/nn/engine/go_features.h"

namespace nn {

// Helper predicate for absl::Condition used by MutexWaker.
inline bool ResReadyTrue(std::atomic<bool>* r) {
  return r->load(std::memory_order_acquire);
}

// Abstract wakeup helper. Workers call Wait() after releasing mu; the
// inference thread calls NotifyAll() before releasing mu.
class Waker {
 public:
  virtual ~Waker() = default;
  // Called WITHOUT mu held. Blocks until res_ready is true.
  virtual void Wait(std::atomic<bool>& res_ready, absl::Mutex& mu) = 0;
  // Called with mu HELD. Signals all waiters.
  virtual void NotifyAll() = 0;
};

// MutexWaker: uses absl::Mutex::LockWhen. Good when #threads ≤ hw_concurrency
// (absl spins rather than sleeping, ~0.6 µs/thread wakeup overhead).
class MutexWaker : public Waker {
 public:
  void Wait(std::atomic<bool>& res_ready, absl::Mutex& mu) override {
    mu.LockWhen(absl::Condition(ResReadyTrue, &res_ready));
    mu.Unlock();
  }
  // No-op: absl wakes LockWhen waiters when mu is unlocked with res_ready set.
  void NotifyAll() override {}
};

// GenCounterWaker: uses an atomic generation counter + notify_all. Good when
// #threads >> hw_concurrency (one FUTEX_WAKE unblocks all threads at once).
class GenCounterWaker : public Waker {
 public:
  void Wait(std::atomic<bool>& res_ready, absl::Mutex& /*mu*/) override {
    uint64_t gen = gen_.load(std::memory_order_acquire);
    while (!res_ready.load(std::memory_order_acquire)) {
      gen_.wait(gen);
      gen = gen_.load(std::memory_order_acquire);
    }
  }
  void NotifyAll() override {
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
  }

 private:
  std::atomic<uint64_t> gen_{0};
};

/*
 * Moves worker threads' NN inputs into an Engine and their results back out.
 * NNInterface (features, symmetries, cache) sits in front of it.
 *
 * Worker side, per thread: Load() hands over the input and marks the thread
 * loaded, Wait() blocks until its result is ready, GetResult() /
 * GetOwnership() read it. Each thread has at most one row outstanding.
 *
 * Implementations differ in how rows map to engine rows and when the engine
 * runs:
 *   RoundBasedBatcher:  engine row = thread id; a batch runs when every
 *                       registered thread has loaded (or on the timeout).
 *   RoundFreeBatcher:   threads queue rows; a batch runs on up to
 *                       `engine_batch` queued rows, in queue order.
 *   PipelinedBatcher:   round-free, and the next batch is queued on the GPU
 *                       while the previous one runs.
 *
 * The owner calls Start() after construction and Stop() before destruction
 * (the inference thread calls virtual methods).
 */
class Batcher {
 public:
  Batcher(int num_threads, std::unique_ptr<Engine> engine,
          std::unique_ptr<Waker> waker);
  virtual ~Batcher();

  Batcher(const Batcher&) = delete;
  Batcher& operator=(const Batcher&) = delete;

  // Starts the inference thread (none with a single thread).
  void Start();
  // Stops and joins the inference thread. Idempotent.
  void Stop();

  Engine* engine() { return engine_.get(); }

  // Worker side.
  virtual void Load(int thread_id, const GoFeatures& features,
                    bool wants_ownership) = 0;
  virtual void Wait(int thread_id);
  virtual void GetResult(int thread_id, NNInferResult& result) = 0;
  virtual void GetOwnership(
      int thread_id, std::array<float, constants::kNumBoardLocs>& own) = 0;

  void RegisterThread(int thread_id) ABSL_LOCKS_EXCLUDED(mu_);
  void UnregisterThread(int thread_id) ABSL_LOCKS_EXCLUDED(mu_);

  // Round-based only; no-ops otherwise. A cached thread does not hold up a
  // round. Explicit signalling: see NNInterface::SignalKind::kExplicit.
  virtual void SetCached(int thread_id, bool cached) {}
  virtual void SignalReadyForInference() {}
  virtual void UnregisterSearchTask() {}

 protected:
  struct ThreadInfo {
    bool registered = true;
    bool loaded = false;  // Row handed over, result not yet ready.
    std::atomic<bool> res_ready{false};

    ThreadInfo() = default;
    ThreadInfo(const ThreadInfo&) = delete;
    ThreadInfo& operator=(const ThreadInfo&) = delete;
  };

  virtual void InferLoop() = 0;
  bool running() const { return running_.load(std::memory_order_acquire); }

  const int num_threads_;
  std::unique_ptr<Engine> engine_;
  std::unique_ptr<Waker> waker_;
  absl::Mutex mu_;
  int num_registered_threads_ ABSL_GUARDED_BY(mu_);
  absl::InlinedVector<ThreadInfo, constants::kMaxNumThreads> threads_;

 private:
  std::atomic<bool> running_{true};
  std::thread infer_thread_;
};

// Engine row = thread id. Runs the engine when every registered thread has
// loaded or is cached (kAuto), or every search task has signalled
// (kExplicit), or on the timeout.
class RoundBasedBatcher final : public Batcher {
 public:
  RoundBasedBatcher(int num_threads, std::unique_ptr<Engine> engine,
                    std::unique_ptr<Waker> waker, int64_t timeout,
                    bool explicit_signal, int num_shared_search_tasks);
  ~RoundBasedBatcher() override;

  void Load(int thread_id, const GoFeatures& features,
            bool wants_ownership) override;
  void Wait(int thread_id) override;
  void GetResult(int thread_id, NNInferResult& result) override;
  void GetOwnership(int thread_id,
                    std::array<float, constants::kNumBoardLocs>& own) override;

  void SetCached(int thread_id, bool cached) override;
  void SignalReadyForInference() override;
  void UnregisterSearchTask() override;

 private:
  void InferLoop() override;
  void Infer() ABSL_LOCKS_EXCLUDED(mu_);
  bool ShouldInfer() const;

  const int64_t timeout_;
  const bool explicit_signal_;
  const int num_shared_search_tasks_;
  int num_signaled_search_tasks_ ABSL_GUARDED_BY(mu_) = 0;
  int num_exited_search_tasks_ ABSL_GUARDED_BY(mu_) = 0;
  // Guarded by mu_: whether the thread's key was cached this round.
  std::vector<char> res_cached_;

  // Stats logged at destruction.
  uint64_t runs_ = 0;
  uint64_t rows_ = 0;
  uint64_t timeout_runs_ = 0;
};

// Threads queue rows at any time; each engine run takes up to `engine_batch`
// queued rows in queue order. Inputs are staged and results copied out per
// thread, so a thread's row is not tied to an engine row. With `timeout` > 0
// (us), once a row is queued the engine waits up to `timeout` for a full
// batch.
class RoundFreeBatcher : public Batcher {
 public:
  RoundFreeBatcher(int num_threads, std::unique_ptr<Engine> engine,
                   std::unique_ptr<Waker> waker, int engine_batch,
                   int64_t timeout);
  ~RoundFreeBatcher() override;

  void Load(int thread_id, const GoFeatures& features,
            bool wants_ownership) override;
  void GetResult(int thread_id, NNInferResult& result) override;
  void GetOwnership(int thread_id,
                    std::array<float, constants::kNumBoardLocs>& own) override;

 protected:
  // Per-thread row. A thread writes `staged` / `wants_ownership` only before
  // queueing, and reads `result` / `ownership` only after res_ready, so the
  // inference thread uses them without the lock in between.
  struct Row {
    GoFeatures staged;
    bool wants_ownership = false;
    NNInferResult result;
    std::array<float, constants::kNumBoardLocs> ownership;
  };
  // Thread ids of one engine batch, in engine row order.
  using Batch = absl::InlinedVector<int, constants::kMaxNumThreads>;

  // One engine run (or, pipelined, one launch); called until Stop() and
  // until !HasInFlight().
  virtual void Step();
  virtual bool HasInFlight() const { return false; }

  // Waits for queued rows and pops up to a batch of them (none once stopped).
  // `num_in_flight`: rows on the GPU whose threads cannot queue yet. With a
  // batch in flight, returns at the timeout even with an empty queue.
  Batch Gather(int num_in_flight) ABSL_LOCKS_EXCLUDED(mu_);
  void LoadRows(const Batch& batch);
  void CopyOut(const Batch& batch);
  void Wake(const Batch& batch) ABSL_LOCKS_EXCLUDED(mu_);

  const int engine_batch_;
  const int64_t timeout_;
  std::vector<Row> rows_;
  std::deque<int> queue_ ABSL_GUARDED_BY(mu_);
  int num_in_flight_ ABSL_GUARDED_BY(mu_) = 0;

  // Stats logged at destruction.
  uint64_t num_rows_ = 0;
  uint64_t batches_ = 0;
  uint64_t timeout_runs_ = 0;

 private:
  void InferLoop() final;
  bool CanGather() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  bool BatchFull() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
};

// Round-free with the next batch queued on the GPU while the previous one
// runs. One host buffer each way; needs engine->SupportsPipelining() and more
// threads than `engine_batch` (2x fills every batch).
class PipelinedBatcher final : public RoundFreeBatcher {
 public:
  PipelinedBatcher(int num_threads, std::unique_ptr<Engine> engine,
                   std::unique_ptr<Waker> waker, int engine_batch,
                   int64_t timeout);
  ~PipelinedBatcher() override;

 private:
  void Step() override;
  bool HasInFlight() const override { return !in_flight_.empty(); }
  // Waits for the in-flight batch, copies its results out and wakes its
  // threads. No-op if nothing is in flight.
  void FinishInFlight();

  Batch in_flight_;  // Inference thread only.
  uint64_t overlapped_launches_ = 0;
};

}  // namespace nn

#endif  // NN_NN_BATCHER_H_
