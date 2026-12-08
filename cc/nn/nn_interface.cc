#include "cc/nn/nn_interface.h"

#include <stdlib.h>

#include <algorithm>
#include <atomic>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "cc/game/symmetry.h"
#include "cc/nn/engine/go_features.h"

namespace nn {

namespace {
using namespace ::core;
using namespace ::game;

std::unique_ptr<Waker> MakeWaker(NNInterface::WakeStrategy strategy) {
  switch (strategy) {
    case NNInterface::WakeStrategy::kMutex:
      return std::make_unique<MutexWaker>();
    case NNInterface::WakeStrategy::kGenCounter:
    default:
      return std::make_unique<GenCounterWaker>();
  }
}

}  // namespace

NNInterface::NNInterface(int num_threads, std::unique_ptr<Engine> engine)
    : NNInterface(num_threads, kTimeoutUs, constants::kDefaultNNCacheSize,
                  std::move(engine), SignalKind::kAuto, -1) {}

NNInterface::NNInterface(int num_threads, int64_t timeout, size_t cache_size,
                         std::unique_ptr<Engine> engine)
    : NNInterface(num_threads, timeout, cache_size, std::move(engine),
                  SignalKind::kAuto, -1) {}

NNInterface::NNInterface(int num_threads, int64_t timeout, size_t cache_size,
                         std::unique_ptr<Engine> engine,
                         WakeStrategy wake_strategy)
    : NNInterface(num_threads, timeout, cache_size, std::move(engine),
                  SignalKind::kAuto, -1, wake_strategy) {}

NNInterface::NNInterface(int num_threads, std::unique_ptr<Engine> engine,
                         SignalKind signal_kind, int num_shared_search_tasks)
    : NNInterface(num_threads, kTimeoutUs, constants::kDefaultNNCacheSize,
                  std::move(engine), signal_kind, num_shared_search_tasks) {}

NNInterface::NNInterface(int num_threads, int64_t timeout, size_t cache_size,
                         std::unique_ptr<Engine> engine, SignalKind signal_kind,
                         int num_shared_search_tasks,
                         WakeStrategy wake_strategy)
    : NNInterface(
          num_threads,
          std::make_unique<PerThreadNNCache>(num_threads, cache_size),
          std::make_unique<RoundBasedBatcher>(
              num_threads, std::move(engine), MakeWaker(wake_strategy), timeout,
              signal_kind == SignalKind::kExplicit, num_shared_search_tasks),
          signal_kind) {
  LOG(INFO) << "NNInterface Initialized. Engine Type: `"
            << KindToString(batcher_->engine()->kind()) << "`";
}

NNInterface::NNInterface(int num_threads, size_t cache_size,
                         std::unique_ptr<Engine> engine, int engine_batch,
                         WakeStrategy wake_strategy, int64_t timeout,
                         bool pipelined)
    : NNInterface(
          num_threads, std::make_unique<SharedNNCache>(cache_size),
          pipelined
              ? std::unique_ptr<Batcher>(std::make_unique<PipelinedBatcher>(
                    num_threads, std::move(engine), MakeWaker(wake_strategy),
                    engine_batch, timeout))
              : std::make_unique<RoundFreeBatcher>(
                    num_threads, std::move(engine), MakeWaker(wake_strategy),
                    engine_batch, timeout),
          SignalKind::kRoundFree) {
  LOG(INFO) << "NNInterface Initialized (round-free, " << num_threads_
            << " threads, engine batch " << engine_batch << ", timeout "
            << timeout << "us, pipelined " << pipelined << "). Engine Type: `"
            << KindToString(batcher_->engine()->kind()) << "`";
}

NNInterface::NNInterface(int num_threads, std::unique_ptr<NNCache> cache,
                         std::unique_ptr<Batcher> batcher,
                         SignalKind signal_kind)
    : num_threads_(num_threads),
      signal_kind_(signal_kind),
      cache_(std::move(cache)),
      thread_state_(num_threads),
      batcher_(std::move(batcher)) {
  batcher_->Start();
}

NNInterface::~NNInterface() {
  batcher_->Stop();
  const uint64_t lookups = cache_lookups_.load();
  if (lookups > 0) {
    LOG(INFO) << "NN cache: " << cache_hits_.load() << " hits / " << lookups
              << " lookups ("
              << 100.0 * static_cast<double>(cache_hits_.load()) / lookups
              << "%)";
  }
}

NNKey NNInterface::MakeKey(const game::Game& game,
                           game::Color color_to_move) const {
  const int num_moves = game.num_moves();
  std::array<game::Loc, constants::kNumLastMoves> last_moves;
  last_moves.fill(kNoopLoc);
  for (int i = 0; i < num_cache_last_moves_; ++i) {
    const int off = num_moves - num_cache_last_moves_ + i;
    if (off >= 0) {
      last_moves[constants::kNumLastMoves - num_cache_last_moves_ + i] =
          game.move(off).loc;
    }
  }
  return NNKey{color_to_move, game.board().hash(), last_moves, game.komi(),
               cache_key_ko_ ? game.board().ko_loc() : kNoopLoc};
}

NNInferResult NNInterface::LoadAndGetInference(int thread_id, const Game& game,
                                               Color color_to_move,
                                               Probability& probability) {
  NNKey cache_key = MakeKey(game, color_to_move);

  cache_lookups_.fetch_add(1, std::memory_order_relaxed);
  if (std::optional<NNInferResult> hit = cache_->Get(thread_id, cache_key)) {
    cache_hits_.fetch_add(1, std::memory_order_relaxed);
    // Cached. Immediately return result.
    batcher_->SetCached(thread_id, true);
    return *hit;
  }

  // Not cached. Load for inference.
  DCHECK(game.moves().size() >= constants::kNumLastMoves);

  Symmetry sym = GetRandomSymmetry(probability.prng());
  batcher_->Load(thread_id, MakeFeatures(game, color_to_move, sym),
                 /*wants_ownership=*/false);
  batcher_->Wait(thread_id);

  NNInferResult infer_result = GetResult(thread_id, sym);

  // Cache this result.
  cache_->Insert(thread_id, cache_key, infer_result);
  return infer_result;
}

std::array<float, constants::kNumBoardLocs> NNInterface::LoadAndGetOwnership(
    int thread_id, const Game& game, Color color_to_move) {
  batcher_->Load(thread_id,
                 MakeFeatures(game, color_to_move, Symmetry::kIdentity),
                 /*wants_ownership=*/true);
  batcher_->Wait(thread_id);

  // Inference result is now ready.
  std::array<float, constants::kNumBoardLocs> ownership;
  batcher_->GetOwnership(thread_id, ownership);
  return ownership;
}

void NNInterface::RegisterThread(int thread_id) {
  batcher_->RegisterThread(thread_id);
}

void NNInterface::UnregisterThread(int thread_id) {
  batcher_->UnregisterThread(thread_id);
}

void NNInterface::LoadEntry(int thread_id, int offset, const game::Game& game,
                            game::Color color_to_move,
                            core::Probability& probability) {
  const int canonical_tid = thread_id + offset;
  ThreadState& state = thread_state_[canonical_tid];
  NNKey cache_key = MakeKey(game, color_to_move);

  cache_lookups_.fetch_add(1, std::memory_order_relaxed);
  if (std::optional<NNInferResult> hit =
          cache_->Get(canonical_tid, cache_key)) {
    cache_hits_.fetch_add(1, std::memory_order_relaxed);
    // Cached. Do not need to wait for this thread. Hold the result for
    // FetchEntry: a shared cache may evict the entry before then.
    state.held_hit = *hit;
    state.hit_held = true;
    batcher_->SetCached(canonical_tid, true);
    return;
  }

  // Not cached. Load for inference.
  DCHECK(game.moves().size() >= constants::kNumLastMoves);

  state.sym = GetRandomSymmetry(probability.prng());
  batcher_->Load(canonical_tid, MakeFeatures(game, color_to_move, state.sym),
                 /*wants_ownership=*/false);
}

NNInferResult NNInterface::FetchEntry(int thread_id, int offset,
                                      const game::Game& game,
                                      game::Color color_to_move) {
  const int canonical_tid = thread_id + offset;
  ThreadState& state = thread_state_[canonical_tid];
  NNKey cache_key = MakeKey(game, color_to_move);

  if (state.hit_held) {
    // Cached at LoadEntry. Return the held entry.
    state.hit_held = false;
    batcher_->SetCached(canonical_tid, false);
    return state.held_hit;
  }

  batcher_->Wait(canonical_tid);

  NNInferResult infer_result = GetResult(canonical_tid, state.sym);

  // Cache this result.
  cache_->Insert(canonical_tid, cache_key, infer_result);
  return infer_result;
}

NNInferResult NNInterface::GetResult(int thread_id, game::Symmetry sym) {
  NNInferResult infer_result;
  batcher_->GetResult(thread_id, infer_result);

  // Unapply symmetry.
  std::array<float, constants::kNumBoardLocs> grid_logits_sym;
  std::array<float, constants::kNumBoardLocs> grid_probs_sym;
  std::array<float, constants::kNumBoardLocs> grid_probs_opt_sym;
  std::copy(infer_result.move_logits.begin(),
            infer_result.move_logits.begin() + constants::kNumBoardLocs,
            grid_logits_sym.begin());
  std::copy(infer_result.move_probs.begin(),
            infer_result.move_probs.begin() + constants::kNumBoardLocs,
            grid_probs_sym.begin());
  std::copy(infer_result.opt_move_probs.begin(),
            infer_result.opt_move_probs.begin() + constants::kNumBoardLocs,
            grid_probs_opt_sym.begin());
  std::array<float, constants::kNumBoardLocs> grid_logits =
      ApplyInverse(sym, grid_logits_sym, BOARD_LEN);
  std::array<float, constants::kNumBoardLocs> grid_probs =
      ApplyInverse(sym, grid_probs_sym, BOARD_LEN);
  std::array<float, constants::kNumBoardLocs> grid_probs_opt =
      ApplyInverse(sym, grid_probs_opt_sym, BOARD_LEN);
  std::copy(grid_logits.begin(), grid_logits.end(),
            infer_result.move_logits.begin());
  std::copy(grid_probs.begin(), grid_probs.end(),
            infer_result.move_probs.begin());
  std::copy(grid_probs_opt.begin(), grid_probs_opt.end(),
            infer_result.opt_move_probs.begin());

  return infer_result;
}

GoFeatures NNInterface::MakeFeatures(const game::Game& game,
                                     game::Color color_to_move,
                                     game::Symmetry sym) const {
  GoFeatures input_features;
  input_features.bsize = BOARD_LEN;
  input_features.color = color_to_move;

  int num_moves = game.num_moves();
  for (int i = 0; i < constants::kNumLastMoves; ++i) {
    int mv_offset = num_moves - constants::kNumLastMoves + i;
    if (mv_offset < 0) {
      input_features.last_moves[i] = kNoopLoc;
      continue;
    } else if (game.move(mv_offset).loc == kPassLoc) {
      input_features.last_moves[i] = kPassLoc;
      continue;
    }
    input_features.last_moves[i] =
        ApplySymmetry(sym, game.move(mv_offset).loc, BOARD_LEN);
  }

  input_features.board = ApplySymmetry(sym, game.board().position(), BOARD_LEN);
  input_features.stones_atari =
      ApplySymmetry(sym, game.board().GetStonesInAtari(), BOARD_LEN);
  input_features.stones_two_liberties =
      ApplySymmetry(sym, game.board().GetStonesWithLiberties(2), BOARD_LEN);
  input_features.stones_three_liberties =
      ApplySymmetry(sym, game.board().GetStonesWithLiberties(3), BOARD_LEN);
  input_features.stones_laddered =
      ApplySymmetry(sym, game.board().GetLadderedStones(), BOARD_LEN);
  input_features.komi = game.komi();
  return input_features;
}

}  // namespace nn
