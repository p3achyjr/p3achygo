// Stress test for the round-free NNInterface (SignalKind::kRoundFree): many
// threads queue rows at any time through LoadAndGetInference,
// LoadEntry / FetchEntry and LoadAndGetOwnership, on an engine whose batch is
// smaller than the thread count. Each thread's position has its own komi, the
// engine echoes the komi of each row, and every thread checks that it gets its
// own value back (no slot mixup, no stale result, no row past the engine
// batch).
//
// Environment variables:
//   TEST_SECONDS=N — seconds per configuration (default 3)

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "cc/core/probability.h"
#include "cc/game/game.h"
#include "cc/nn/engine/engine.h"
#include "cc/nn/nn_interface.h"
// After the absl headers, so doctest's CHECK is the one in effect.
#include "cc/core/doctest_include.h"

namespace nn {
namespace {

int TestSeconds() {
  const char* env = std::getenv("TEST_SECONDS");
  if (env) {
    int val = std::atoi(env);
    if (val > 0) return val;
  }
  return 3;
}

// Echoes each row's komi. Rows past the batch size, or a GetBatch of a row
// that the last RunInference did not load, are errors.
class EchoEngine final : public Engine {
 public:
  explicit EchoEngine(int batch_size)
      : batch_size_(batch_size), in_(batch_size), out_(batch_size) {}

  Kind kind() override { return Kind::kUnknown; }
  std::string path() override { return "echo"; }

  void LoadBatch(int i, const GoFeatures& f) override {
    if (i < 0 || i >= batch_size_) {
      bad_row_.store(true);
      return;
    }
    in_[i] = f.komi;
    ++loaded_;
  }
  void RunInference(int) override {
    max_rows_ = std::max(max_rows_, loaded_);
    if (loaded_ > 1) multi_row_batches_.fetch_add(1);
    batches_.fetch_add(1);
    for (int i = 0; i < batch_size_; ++i) {
      out_[i] = i < loaded_ ? in_[i] : -1.0f;
      std::this_thread::yield();
    }
    loaded_ = 0;
  }
  void GetBatch(int i, NNInferResult& r) override {
    if (i < 0 || i >= batch_size_ || out_[i] < 0) bad_row_.store(true);
    r = NNInferResult{};
    r.move_logits.fill(out_[i]);
    r.move_probs.fill(out_[i]);
    r.opt_move_probs.fill(out_[i]);
    r.value_probs.fill(out_[i]);
  }
  void GetOwnership(int i,
                    std::array<float, constants::kNumBoardLocs>& own) override {
    if (i < 0 || i >= batch_size_ || out_[i] < 0) bad_row_.store(true);
    own.fill(out_[i] + 0.5f);
  }

  bool bad_row() const { return bad_row_.load(); }
  int max_rows() const { return max_rows_; }
  int64_t batches() const { return batches_.load(); }
  int64_t multi_row_batches() const { return multi_row_batches_.load(); }

 private:
  const int batch_size_;
  // Written and read only by the inference thread.
  std::vector<float> in_;
  std::vector<float> out_;
  int loaded_ = 0;
  int max_rows_ = 0;
  std::atomic<int64_t> batches_{0};
  std::atomic<int64_t> multi_row_batches_{0};
  std::atomic<bool> bad_row_{false};
};

// Echo engine for pipelined use. Models a CUDA stream: a thread runs queued
// ops in order, with jitter. Host input `in_` is read only by the input-copy
// op, host output `out_` written only by the output-copy op. Flags a host
// write to `in_` while an input copy is pending, a host read of `out_` while
// an output copy is pending, and any row it did not compute.
class StreamEchoEngine final : public Engine {
 public:
  explicit StreamEchoEngine(int batch_size)
      : batch_size_(batch_size),
        in_(batch_size, -1.0f),
        dev_in_(batch_size, -1.0f),
        dev_out_(batch_size, -1.0f),
        out_(batch_size, -1.0f),
        stream_([this] { RunStream(); }) {}
  ~StreamEchoEngine() {
    {
      std::lock_guard<std::mutex> l(mu_);
      done_ = true;
    }
    cv_.notify_all();
    stream_.join();
  }

  Kind kind() override { return Kind::kUnknown; }
  std::string path() override { return "stream-echo"; }
  bool SupportsPipelining() override { return true; }

  void LoadBatch(int i, const GoFeatures& f) override {
    if (i < 0 || i >= batch_size_ || completed_.load() < h2d_seq_) {
      bad_row_.store(true);
      return;
    }
    in_[i] = f.komi;
    ++loaded_;
  }
  void RunInference(int n) override {
    LaunchInference(n);
    LaunchOutputCopy();
    WaitOutputs();
  }
  void WaitInputsConsumed() override { WaitFor(h2d_seq_); }
  void LaunchInference(int) override {
    const int rows = loaded_;
    loaded_ = 0;
    max_rows_ = std::max(max_rows_, rows);
    if (rows > 1) multi_row_batches_.fetch_add(1);
    batches_.fetch_add(1);
    h2d_seq_ = Enqueue([this, rows] {
      for (int i = 0; i < batch_size_; ++i) {
        dev_in_[i] = i < rows ? in_[i] : -1.0f;
        std::this_thread::yield();
      }
    });
    Enqueue([this] {
      std::this_thread::sleep_for(std::chrono::microseconds(jitter_() % 300));
      for (int i = 0; i < batch_size_; ++i) dev_out_[i] = dev_in_[i];
    });
  }
  void LaunchOutputCopy() override {
    d2h_seq_ = Enqueue([this] {
      for (int i = 0; i < batch_size_; ++i) {
        out_[i] = dev_out_[i];
        std::this_thread::yield();
      }
    });
  }
  void WaitOutputs() override { WaitFor(d2h_seq_); }
  void GetBatch(int i, NNInferResult& r) override {
    if (i < 0 || i >= batch_size_ || out_[i] < 0 ||
        completed_.load() < d2h_seq_)
      bad_row_.store(true);
    r = NNInferResult{};
    r.move_logits.fill(out_[i]);
    r.move_probs.fill(out_[i]);
    r.opt_move_probs.fill(out_[i]);
    r.value_probs.fill(out_[i]);
  }
  void GetOwnership(int i,
                    std::array<float, constants::kNumBoardLocs>& own) override {
    if (i < 0 || i >= batch_size_ || out_[i] < 0 ||
        completed_.load() < d2h_seq_)
      bad_row_.store(true);
    own.fill(out_[i] + 0.5f);
  }

  bool bad_row() const { return bad_row_.load(); }
  int max_rows() const { return max_rows_; }
  int64_t batches() const { return batches_.load(); }
  int64_t multi_row_batches() const { return multi_row_batches_.load(); }

 private:
  int64_t Enqueue(std::function<void()> op) {
    int64_t seq;
    {
      std::lock_guard<std::mutex> l(mu_);
      ops_.push_back(std::move(op));
      seq = ++enqueued_;
    }
    cv_.notify_all();
    return seq;
  }
  void WaitFor(int64_t seq) {
    while (completed_.load() < seq) std::this_thread::yield();
  }
  void RunStream() {
    while (true) {
      std::function<void()> op;
      {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [this] { return done_ || !ops_.empty(); });
        if (ops_.empty()) return;
        op = std::move(ops_.front());
        ops_.pop_front();
      }
      std::this_thread::sleep_for(std::chrono::microseconds(jitter_() % 50));
      op();
      completed_.fetch_add(1);
    }
  }

  const int batch_size_;
  // in_: host thread writes, stream reads. out_: stream writes, host reads.
  std::vector<float> in_;
  std::vector<float> dev_in_;
  std::vector<float> dev_out_;
  std::vector<float> out_;
  // Inference thread only.
  int loaded_ = 0;
  int max_rows_ = 0;
  int64_t h2d_seq_ = 0;
  int64_t d2h_seq_ = 0;
  std::atomic<int64_t> batches_{0};
  std::atomic<int64_t> multi_row_batches_{0};
  std::atomic<bool> bad_row_{false};
  // Stream.
  std::mt19937 jitter_{12345};  // stream thread only
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> ops_;
  int64_t enqueued_ = 0;
  bool done_ = false;
  std::atomic<int64_t> completed_{0};
  std::thread stream_;
};

template <typename EngineT>
void RunRoundFreeStress(int num_threads, int engine_batch, size_t cache_size,
                        NNInterface::WakeStrategy wake, int64_t timeout = 0,
                        bool pipelined = false) {
  auto* engine = new EngineT(engine_batch);
  NNInterface nn_interface(num_threads, cache_size,
                           std::unique_ptr<Engine>(engine), engine_batch, wake,
                           timeout, pipelined);
  CHECK(nn_interface.signal_kind() == NNInterface::SignalKind::kRoundFree);
  std::atomic<bool> stop{false};
  std::atomic<int> wrong{0};
  std::atomic<int64_t> calls{0};

  auto worker = [&](int tid) {
    core::Probability prob(static_cast<uint64_t>(tid) + 1);
    std::mt19937 rng(static_cast<uint32_t>(tid) * 2654435761u);
    game::Game game;
    // Each thread's komi is its id; with the cache on, a hit for this key is
    // this thread's own earlier result.
    game.SetKomi(static_cast<float>(tid));
    const float expected = static_cast<float>(tid);
    while (!stop.load(std::memory_order_relaxed)) {
      const int op = rng() % 3;
      if (op == 0) {
        NNInferResult r =
            nn_interface.LoadAndGetInference(tid, game, BLACK, prob);
        if (r.value_probs[0] != expected || r.move_logits[0] != expected) {
          wrong.fetch_add(1);
        }
      } else if (op == 1) {
        nn_interface.LoadEntry(tid, /*offset=*/0, game, BLACK, prob);
        if (rng() % 4 == 0) std::this_thread::yield();
        NNInferResult r =
            nn_interface.FetchEntry(tid, /*offset=*/0, game, BLACK);
        if (r.value_probs[0] != expected || r.move_logits[0] != expected) {
          wrong.fetch_add(1);
        }
      } else {
        std::array<float, constants::kNumBoardLocs> own =
            nn_interface.LoadAndGetOwnership(tid, game, BLACK);
        if (own[0] != expected + 0.5f) wrong.fetch_add(1);
      }
      calls.fetch_add(1, std::memory_order_relaxed);
    }
  };

  std::vector<std::thread> workers;
  for (int tid = 0; tid < num_threads; ++tid) {
    workers.emplace_back(worker, tid);
  }
  std::this_thread::sleep_for(std::chrono::seconds(TestSeconds()));
  stop.store(true);
  for (auto& w : workers) w.join();

  INFO("threads=" << num_threads << " batch=" << engine_batch
                  << " cache=" << cache_size << " wake=" << int(wake)
                  << " timeout=" << timeout << " pipelined=" << pipelined
                  << " calls=" << calls.load()
                  << " batches=" << engine->batches()
                  << " multi_row_batches=" << engine->multi_row_batches()
                  << " max_rows=" << engine->max_rows());
  CHECK(wrong.load() == 0);
  CHECK(!engine->bad_row());
  CHECK(engine->max_rows() <= engine_batch);
  CHECK(calls.load() > 0);
  if (cache_size == 0 && engine_batch > 1) {
    CHECK(engine->multi_row_batches() > 0);
  }
}

}  // namespace

TEST_CASE("NNInterface round-free: thread / batch / cache / wake sweep") {
  for (auto wake : {NNInterface::WakeStrategy::kGenCounter,
                    NNInterface::WakeStrategy::kMutex}) {
    for (size_t cache_size : {size_t{0}, size_t{4096}}) {
      RunRoundFreeStress<EchoEngine>(/*num_threads=*/2, /*engine_batch=*/1,
                                     cache_size, wake);
      RunRoundFreeStress<EchoEngine>(/*num_threads=*/32, /*engine_batch=*/16,
                                     cache_size, wake);
      RunRoundFreeStress<EchoEngine>(/*num_threads=*/64, /*engine_batch=*/64,
                                     cache_size, wake);
      // Batch-fill wait.
      RunRoundFreeStress<EchoEngine>(/*num_threads=*/32, /*engine_batch=*/16,
                                     cache_size, wake, /*timeout=*/500);
      RunRoundFreeStress<EchoEngine>(/*num_threads=*/64, /*engine_batch=*/64,
                                     cache_size, wake, /*timeout=*/2000);
    }
  }
}

TEST_CASE("NNInterface round-free: pipelined, stream-modelled engine") {
  for (auto wake : {NNInterface::WakeStrategy::kGenCounter,
                    NNInterface::WakeStrategy::kMutex}) {
    for (size_t cache_size : {size_t{0}, size_t{4096}}) {
      for (int64_t timeout : {int64_t{0}, int64_t{500}}) {
        for (auto [threads, batch] :
             {std::pair{2, 1}, std::pair{8, 4}, std::pair{32, 16},
              std::pair{64, 16}, std::pair{24, 16}}) {
          RunRoundFreeStress<StreamEchoEngine>(threads, batch, cache_size, wake,
                                               timeout,
                                               /*pipelined=*/true);
        }
      }
    }
  }
}

}  // namespace nn
