#ifndef NN_INTERFACE_H_
#define NN_INTERFACE_H_

#include <array>
#include <atomic>
#include <optional>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/hash/hash.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "cc/constants/constants.h"
#include "cc/core/probability.h"
#include "cc/game/color.h"
#include "cc/game/game.h"
#include "cc/game/symmetry.h"
#include "cc/nn/engine/engine.h"
#include "cc/nn/nn_batcher.h"
#include "cc/nn/nn_cache.h"

namespace tensorflow {
class GraphDef;
class Tensor;
}  // namespace tensorflow

namespace nn {

/*
 * Bridge between `Board` and other game objects to NN evaluation.
 *
 * This is an interface containing a single model. Each thread will fill its
 * slot in the neural network batch, and when the batch is full, inference will
 * be performed.
 */
class NNInterface final {
 public:
  enum class SignalKind : uint8_t {
    kAuto = 0,
    kExplicit = 1,
    // Round-free search: workers queue rows at any time; the inference thread
    // runs up to `engine_batch` queued rows (FIFO) as soon as one is queued.
    // Rows are staged per thread and results copied out per thread, so a
    // thread's row is not tied to an engine row. SignalReadyForInference()
    // has no effect. Built with the round-free constructor only.
    kRoundFree = 2,
  };

  // How workers are notified when inference completes.
  //   kMutex:      absl::Mutex::Await — best when #threads ≤ hw_concurrency
  //                (absl spins rather than sleeping; ~0.6 µs/thread wakeup).
  //   kGenCounter: atomic generation counter + notify_all — best when
  //                #threads >> hw_concurrency (one FUTEX_WAKE for all).
  enum class WakeStrategy : uint8_t {
    kMutex = 0,
    kGenCounter = 1,
  };

  // Lightweight view of a contiguous slice of thread slots within an
  // NNInterface. Bakes in `task_offset` so callers (Search, LeafEvaluator)
  // never have to pass it explicitly.
  struct Slot {
    Slot(NNInterface* nn_interface, int task_offset)
        : nn_interface_(nn_interface), task_offset_(task_offset) {}

    SignalKind signal_kind() const { return nn_interface_->signal_kind(); }

    void LoadEntry(int thread_id, const game::Game& game,
                   game::Color color_to_move, core::Probability& probability) {
      nn_interface_->LoadEntry(thread_id, task_offset_, game, color_to_move,
                               probability);
    }

    NNInferResult FetchEntry(int thread_id, const game::Game& game,
                             game::Color color_to_move) {
      return nn_interface_->FetchEntry(thread_id, task_offset_, game,
                                       color_to_move);
    }

    // Routes through canonical_tid = thread_id + task_offset.
    NNInferResult LoadAndGetInference(int thread_id, const game::Game& game,
                                      game::Color color_to_move,
                                      core::Probability& probability) {
      return nn_interface_->LoadAndGetInference(thread_id + task_offset_, game,
                                                color_to_move, probability);
    }

    void SignalReadyForInference() { nn_interface_->SignalReadyForInference(); }
    void UnregisterSearchTask() { nn_interface_->UnregisterSearchTask(); }

   private:
    NNInterface* nn_interface_;
    int task_offset_;
  };

  Slot MakeSlot(int task_offset) { return Slot(this, task_offset); }

  NNInterface(int num_threads, std::unique_ptr<Engine> engine);
  NNInterface(int num_threads, int64_t timeout, size_t cache_size,
              std::unique_ptr<Engine> engine);
  // Convenience ctor for testing: same as above but with explicit WakeStrategy.
  NNInterface(int num_threads, int64_t timeout, size_t cache_size,
              std::unique_ptr<Engine> engine, WakeStrategy wake_strategy);

  // We only specify signal_kind during parallel search, meaning we also need to
  // specify how many search tasks share this interface.
  NNInterface(int num_threads, std::unique_ptr<Engine> engine,
              SignalKind signal_kind, int num_shared_search_tasks);
  NNInterface(int num_threads, int64_t timeout, size_t cache_size,
              std::unique_ptr<Engine> engine, SignalKind signal_kind,
              int num_shared_search_tasks,
              WakeStrategy wake_strategy = WakeStrategy::kGenCounter);
  // Round-free search (SignalKind::kRoundFree). `engine` has batch size
  // `engine_batch`, at most `num_threads`. With `timeout` > 0 (us), once a row
  // is queued the engine waits up to `timeout` for a full batch, or for every
  // registered thread without a row on the GPU to queue one; with 0 it runs
  // at once.
  // `pipelined`: queue the next batch on the engine while the previous one is
  // still running (needs engine->SupportsPipelining(), and more threads than
  // `engine_batch` to fill it).
  NNInterface(int num_threads, size_t cache_size,
              std::unique_ptr<Engine> engine, int engine_batch,
              WakeStrategy wake_strategy = WakeStrategy::kGenCounter,
              int64_t timeout = 0, bool pipelined = false);
  ~NNInterface();

  // Disable Copy
  NNInterface(NNInterface const&) = delete;
  NNInterface& operator=(NNInterface const&) = delete;

  SignalKind signal_kind() const { return signal_kind_; }

  // Controls how many of the most-recent moves are included in the NN cache
  // key. Range [0, kNumLastMoves]. Default: kNumLastMoves (5).
  void SetNumCacheLastMoves(int n) { num_cache_last_moves_ = n; }

  // Whether to include the board's simple-ko point in the NN cache key.
  void SetCacheKeyKo(bool b) { cache_key_ko_ = b; }

  // Blocks until result is ready.
  NNInferResult LoadAndGetInference(int thread_id, const game::Game& game,
                                    game::Color color_to_move,
                                    core::Probability& probability);

  // Just get ownership.
  std::array<float, constants::kNumBoardLocs> LoadAndGetOwnership(
      int thread_id, const game::Game& game, game::Color color_to_move);

  void RegisterThread(int thread_id);
  void UnregisterThread(int thread_id);

  // async API
  void LoadEntry(int thread_id, int offset, const game::Game& game,
                 game::Color color_to_move, core::Probability& probability);
  NNInferResult FetchEntry(int thread_id, int offset, const game::Game& game,
                           game::Color color_to_move);
  void SignalReadyForInference() { batcher_->SignalReadyForInference(); }
  void UnregisterSearchTask() { batcher_->UnregisterSearchTask(); }

 private:
  static constexpr int64_t kTimeoutUs = 400;

  // Per-thread front-end state. Owner thread only.
  struct ThreadState {
    game::Symmetry sym = game::Symmetry::kIdentity;
    // LoadEntry found its key in the cache and holds the result for the
    // matching FetchEntry (a shared cache may evict the entry in between).
    bool hit_held = false;
    NNInferResult held_hit;
  };

  NNInterface(int num_threads, std::unique_ptr<NNCache> cache,
              std::unique_ptr<Batcher> batcher, SignalKind signal_kind);

  GoFeatures MakeFeatures(const game::Game& game, game::Color color_to_move,
                          game::Symmetry sym) const;
  // Reads `thread_id`'s result from the batcher and undoes `sym`.
  NNInferResult GetResult(int thread_id, game::Symmetry sym);
  NNKey MakeKey(const game::Game& game, game::Color color_to_move) const;

  std::string id_;
  const int num_threads_;
  const SignalKind signal_kind_;
  int num_cache_last_moves_ = constants::kNumLastMoves;
  bool cache_key_ko_ = false;

  // Per-thread LRU caches, or one shared cache in round-free mode.
  std::unique_ptr<NNCache> cache_;
  std::vector<ThreadState> thread_state_;
  std::unique_ptr<Batcher> batcher_;

  std::atomic<uint64_t> cache_lookups_{0};
  std::atomic<uint64_t> cache_hits_{0};
};

}  // namespace nn

#endif
