#include "cc/selfplay/self_play_thread.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <sstream>
#include <tuple>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "cc/constants/constants.h"
#include "cc/core/file_log_sink.h"
#include "cc/core/heap.h"
#include "cc/core/probability.h"
#include "cc/game/color.h"
#include "cc/game/game.h"
#include "cc/mcts/gumbel.h"
#include "cc/mcts/node_table.h"
#include "cc/mcts/tree.h"
#include "cc/recorder/game_recorder.h"
#include "cc/recorder/move_search_stats.h"
#include "cc/selfplay/fork_manager.h"
#include "cc/selfplay/move_sel_manager.h"
#include "cc/selfplay/reuse_buffer.h"

#define LOG_TO_SINK(severity, sink) LOG(severity).ToSinkOnly(&sink)

namespace selfplay {
namespace {
using namespace ::game;
using namespace ::core;
using namespace ::mcts;
using namespace ::nn;
using namespace ::recorder;

// Whether the current thread should log.
static constexpr int kShouldLogShard = 8;

// Variable fast search (SPConfig::variable_fast_search). One anchor A per
// process, shared by all threads. Each fast move moves A by
// kVfsGain * (target - n), so the mean request converges to the target. A
// starts at kVfsInitAnchorRatio * target: at target 50, arm B self-play held A
// at 77.2 over 2.9M fast moves (2026-12-19).
static constexpr float kVfsInitAnchorRatio = 1.55f;
static constexpr float kVfsGain = 0.001f;
std::mutex vfs_mu;
float vfs_anchor = -1.0f;

// Returns the fast-move request for `n_pre` reused root visits and updates the
// anchor. Sets `anchor_used` to the anchor before the update.
int VfsRequest(int n_pre, int target, float* anchor_used) {
  std::lock_guard<std::mutex> lock(vfs_mu);
  if (vfs_anchor < 0.0f) vfs_anchor = kVfsInitAnchorRatio * target;
  int n = std::max(0, static_cast<int>(std::lround(vfs_anchor - n_pre / 2.0f)));
  // SearchRoot treats n == 1 as a raw-policy sample, so use the tree instead.
  if (n == 1) n = 0;
  *anchor_used = vfs_anchor;
  vfs_anchor += kVfsGain * (target - n);
  return n;
}

// Probability to add any state to the seen buffer. Default = ~1 per game.
static constexpr float kAddSeenStateProb = 0.003f;

// Max Number of beginning moves to sample directly.
static constexpr int kMaxNumRawPolicyMoves = 30;

// Probability of exploration.
static constexpr float kOpeningExploreProb = 1.0f;

// Probability of handicap game.
static constexpr float kHandicapGame = 0.05f;

// Probability of starting from 1-4 random corner moves (lines 3-5, distinct
// corners), followed by normal opening sampling.
static constexpr float kCornerOpeningProb = 0.10f;

// Raw-policy opening draws that land on the first/second line with a prior
// below kEdgeResamplePriorMin are redrawn with these per-draw probabilities,
// at most kMaxEdgeResamples times.
static constexpr float kFirstLineResampleProb = 0.8f;
static constexpr float kSecondLineResampleProb = 0.3f;
static constexpr float kEdgeResamplePriorMin = 0.01f;
static constexpr int kMaxEdgeResamples = 10;

// Thresholds at which to compute pass-alive regions.
static constexpr int kComputePAMoveNums[] = {200, 250, 300, 350, 400};

// Probability that game is selected for full tree logging (currently broken).
static constexpr float kLogFullTreeProb = 0.0f;  // .002;

// Probability that we pick a move for training.
static constexpr float kMoveSelectedForTrainingProb = 0.25f;

// Base probability that we over-search a node.
static constexpr float kOverSearchNodeProb = 0.15f;

// Threshold beneath which we are down bad (should resign).
static constexpr float kDownBadThreshold = -0.90f;

// Number of most recent root values (one side winning in all of them) needed
// before we are down bad (KataGo reduceVisitsThresholdLookback).
static constexpr int kNumDownBadMovesThreshold = 3;

// Minimum fraction of the base selection probability kept for decided
// positions (KataGo selfplay reducedVisitsWeight = 0.1).
static constexpr float kDownBadMinSelectWeight = 0.1f;

// Down-bad trainable moves searched with fewer than this many visits use
// kDownBadSmallK considered moves instead of the selected k.
static constexpr int kDownBadSmallNThreshold = 160;
static constexpr int kDownBadSmallK = 8;

// PUCT used for fast search.
static constexpr float kPuctFastSearchProb = 0.25;

// Probability of starting from a mined sgfpos position (taken from the empty
// share).
static constexpr float kSgfPosProb = 0.05f;

// For kOsc sgfpos starts, the down-bad reduction of full searches is off for
// this many plies.
static constexpr int kSgfPosOscPlies = 20;

// Empty and corner games play N = floor(Exp(1) * kOpeningPlyScale) opening
// plies (uncapped, any parity). The first n1 of them (NumLightOpeningMoves)
// are light plies: kLightOpeningK Gumbel candidates, one visit each, sampled
// by OpeningWeight of their winrate. The other n2 = N - n1 plies sample the raw
// policy at a temperature decaying linearly from 1 + 1/n2 to 1.
static constexpr float kOpeningPlyScale = 16.0f;
static constexpr int kLightOpeningK = 10;

// Whether the thread should continue running.
static std::atomic<bool> running = true;

void AddNewInitState(ReuseBuffer* buffer, const Game& game, const Board& board,
                     Color color_to_move, int abs_move_num,
                     float regret = 0.0f) {
  absl::InlinedVector<Move, constants::kNumLastMoves> last_moves;
  for (int off = constants::kNumLastMoves; off > 0; --off) {
    // game.move() handles the kMoveOffset, so abs_move_num - off can be as
    // low as -kMoveOffset (accessing the initial last_moves noops).
    last_moves.emplace_back(game.move(abs_move_num - off));
  }
  CHECK(last_moves.size() == constants::kNumLastMoves);
  buffer->Add(InitState{board, last_moves, color_to_move, abs_move_num},
              regret);
}

// (color, board, move, nn_value, mcts_value, is_eligible)
using PositionsForRegret =
    std::vector<std::tuple<Color, Board, game::Loc, float, float, bool>>;

struct RegretCmp {
  bool operator()(
      const std::tuple<float, int, Color, Board, Loc, float, float>& e0,
      const std::tuple<float, int, Color, Board, Loc, float, float>& e1) const {
    return std::get<0>(e0) < std::get<0>(e1);
  }
};

// Computes per-position regret via forward EMA over Q values, then adds the
// top `max_states` highest-regret positions to the reuse buffer.
void AddRegretGuidedStates(Probability& probability, ReuseBuffer* reuse_buffer,
                           const Game& game,
                           const PositionsForRegret& positions_for_regret,
                           int max_states = 1) {
  // EMA decay per step. Effective weight at step k = kRegretEmaDecay^k;
  // horizon where weight drops to ~5% is log(0.05)/log(kRegretEmaDecay) steps.
  static constexpr float kRegretEmaDecay = 0.94f;  // ~50 step horizon
  static constexpr int kRegretHorizon = 50;
  if (max_states <= 0) {
    return;
  }

  CHECK(positions_for_regret.size() == (size_t)game.num_moves())
      << "positions_for_regret size " << positions_for_regret.size()
      << " != game.num_moves() " << game.num_moves();

  core::Heap<std::tuple<float, int, Color, Board, Loc, float, float>, RegretCmp>
      regret_buffer(RegretCmp{});
  for (int mv_num = 0; mv_num < (int)positions_for_regret.size(); ++mv_num) {
    const auto& [color, board, move, nn_v, v, is_eligible] =
        positions_for_regret[mv_num];
    if (!is_eligible) {
      continue;
    }

    const float z = game.result().winner == color ? 1.5f : -1.5f;

    // Weighted average of future Q values from color's perspective.
    float future_v_ema = 0.0f;
    float weight = 1.0f;
    float weight_sum = 0.0f;
    for (int k = 1;
         k < kRegretHorizon && mv_num + k < (int)positions_for_regret.size();
         ++k) {
      const auto& [ck, bk, mk, nn_vk, vk, ek] =
          positions_for_regret[mv_num + k];
      weight *= kRegretEmaDecay;
      if (!ek) continue;
      const float vk_color = (ck == color) ? vk : -vk;
      future_v_ema += weight * vk_color;
      weight_sum += weight;
    }
    if (weight_sum > 0.0f) future_v_ema /= weight_sum;

    // All Q values including self.
    const float v_ema =
        (v + future_v_ema * kRegretEmaDecay) / (1 + kRegretEmaDecay);
    // Interpolate z. Use constant factor b/c z changes the regret scale.
    const float future_v_ema_with_z = future_v_ema * .8 + z * .2;

    // How different is the game than the NN expected?
    const float nn_v_miseval_score = std::abs(nn_v - v_ema);
    // How much did the winrate drift after this move?
    const float wr_drift_score = std::abs(v - future_v_ema);
    // How different is short-term value from the game result?
    // Only count this term if v_ema is in the opposite direction.
    const float v_miseval_score =
        std::abs(std::max(v_ema - z - std::abs(z), 0.0f));
    const float nn_v_miseval_squared = nn_v_miseval_score * nn_v_miseval_score;
    const float wr_drift_squared = wr_drift_score * wr_drift_score;
    const float v_miseval_squared = v_miseval_score * v_miseval_score;
    const float regret =
        nn_v_miseval_squared + wr_drift_squared + v_miseval_squared;

    // Skip positions that are too won/lost: same attenuation as GoExploit.
    // Linearly attenuate from |v|=0.5 to 0 at |v|=0.9.
    const float winrate_correction = [](const float v) {
      static constexpr float kMaxV = 0.9f;
      static constexpr float kAnnealStart = 0.5f;
      if (std::abs(v) > kMaxV) return 0.0f;
      if (std::abs(v) <= kAnnealStart) return 1.0f;
      return (kMaxV - std::abs(v)) / (kMaxV - kAnnealStart);
    }(v);
    const float mv_num_correction = [](const int mv_num) {
      static constexpr int kMinAnnealMove = 100;
      static constexpr int kInterval = 100;
      const float offset = std::clamp(mv_num - kMinAnnealMove, 0, kInterval);
      const float p = 1.0 - (offset / kInterval);
      return std::clamp(std::pow(p, 1.2), 0.0, 1.0);
    }(game.init_mv_num() + mv_num);
    const float regret_add_prob = mv_num_correction * winrate_correction;
    if (probability.Uniform() >= regret_add_prob) continue;

    regret_buffer.PushHeap({regret, mv_num, color, board, move, v, z});
  }

  // Add the top highest-regret positions to the reuse buffer.
  // mv_num is 0-indexed from game start (same scale as game.num_moves()),
  // so it can be passed directly to AddNewInitState as abs_move_num.
  for (int i = 0; i < (max_states + 4) && regret_buffer.Size() > 0; ++i) {
    const auto [regret, mv_num, color, board, move, v, z] =
        regret_buffer.PopHeap();
    AddNewInitState(reuse_buffer, game, board, color, mv_num, regret);
  }
}

InitState GetInitState(Probability& probability, GoExploitReuseBuffer* buffer,
                       float use_seen_state_prob, int num_games_played,
                       const std::vector<SgfPos>& sgfpos) {
  const float komi =
      std::round(7.0f + std::clamp(probability.Gaussian(), -3.0f, 3.0f)) +
      (probability.Uniform() < 0.5f ? -0.5f : 0.5f);
  InitState s0 =
      InitState{Board(komi),
                {kNoopMove, kNoopMove, kNoopMove, kNoopMove, kNoopMove},
                BLACK,
                0,
                FirstMoveBehavior::kSample,
                InitState::Kind::kEmpty};
  float p = probability.Uniform();
  if (p <= kHandicapGame) {
    int handicap = std::floor(probability.Uniform() * 3 + 2);
    float komi = (handicap - 2) * 14 + 20.5;  // katago ;)
    return InitState{Board(handicap, komi),
                     {kNoopMove, kNoopMove, kNoopMove, kNoopMove, kNoopMove},
                     WHITE,
                     0,
                     FirstMoveBehavior::kSample,
                     InitState::Kind::kHandicap};
  } else if (p <= kHandicapGame + use_seen_state_prob) {
    std::optional<InitState> seen_state = buffer->Get();
    if (!seen_state) {
      return s0;
    }
    seen_state->kind = InitState::Kind::kGoExploit;
    return seen_state.value();
  } else if (p <= kHandicapGame + use_seen_state_prob + kCornerOpeningProb) {
    // Play 1-4 moves in distinct random corners, each on lines 3-5.
    int corners[] = {0, 1, 2, 3};
    const int num_moves = RandRange(probability.prng(), 1, 5);
    s0.kind = InitState::Kind::kCorner;
    s0.move_num = num_moves;
    s0.last_moves.clear();
    for (int i = 0; i < constants::kNumLastMoves - num_moves; ++i) {
      s0.last_moves.emplace_back(kNoopMove);
    }

    for (int i = 0; i < num_moves; ++i) {
      std::swap(corners[i], corners[RandRange(probability.prng(), i, 4)]);
      // Offsets from the corner (lines 3-5). 3-3, 3-4 and 4-3 are listed
      // twice so they carry double the weight of the other six points.
      static constexpr Loc kCornerOffsets[12] = {
          {2, 2}, {2, 2}, {2, 3}, {2, 3}, {3, 2}, {3, 2},
          {3, 3}, {2, 4}, {4, 2}, {3, 4}, {4, 3}, {4, 4}};
      const Loc d = kCornerOffsets[RandRange(probability.prng(), 0, 12)];
      const int di = d.i;
      const int dj = d.j;
      const Loc loc{corners[i] & 1 ? BOARD_LEN - 1 - di : di,
                    corners[i] & 2 ? BOARD_LEN - 1 - dj : dj};
      s0.board.PlayMove(loc, s0.color_to_move);
      s0.last_moves.emplace_back(Move{s0.color_to_move, loc});
      s0.color_to_move = game::OppositeColor(s0.color_to_move);
    }

    return s0;
  }

  if (p <= kHandicapGame + use_seen_state_prob + kCornerOpeningProb +
               kSgfPosProb &&
      !sgfpos.empty()) {
    const int index = RandRange(probability.prng(), 0, sgfpos.size());
    InitState s = sgfpos[index].state;
    s.sgfpos_index = index;
    return s;
  }

  // fall back to empty game.
  return s0;
}

// Weight of a light-searched opening move with winrate `wr` (mover's view):
// d = 1 - |2 wr - 1|; weight d for wr in [.4, .6], d^2 outside.
float OpeningWeight(float wr) {
  const float c = std::clamp(wr, 0.0f, 1.0f);
  const float d = 1.0f - std::abs(2.0f * c - 1.0f);
  const float w = (c >= 0.4f && c <= 0.6f) ? d : d * d;
  return std::max(w, 1e-6f);
}

// Number of light plies among `n` opening plies: all of them for n <= 8, else
// round(n * max(1/4, (8/n)^(ln 4 / ln 7.5))) (falls to 1/4 at n = 60).
int NumLightOpeningMoves(int n) {
  if (n <= 8) return n;
  return static_cast<int>(std::lround(
      n * std::max(0.25, std::pow(8.0 / n, std::log(4.0) / std::log(7.5)))));
}

std::string ToString(const ForkKind& kind) {
  switch (kind) {
    case ForkKind::kEarly:
      return "kEarly";
    case ForkKind::kLate:
      return "kLate";
    case ForkKind::kSampleT1:
      return "kSampleT1";
    case ForkKind::kSampleT2:
      return "kSampleT2";
    case ForkKind::kSampleUniform:
      return "kSampleUniform";
    case ForkKind::kRegret:
      return "kRegret";
    case ForkKind::kUniform:
      return "kUniform";
    default:
      return "Unknown";
  }
}

std::string ToString(const InitState::Kind& kind) {
  switch (kind) {
    case InitState::Kind::kEmpty:
      return "Empty";
    case InitState::Kind::kHandicap:
      return "Handicap";
    case InitState::Kind::kGoExploit:
      return "GoExploit";
    case InitState::Kind::kRegret:
      return "Regret";
    case InitState::Kind::kCorner:
      return "Corner";
    case InitState::Kind::kSgfPos:
      return "SgfPos";
    default:
      return "Unknown";
  }
}

std::string ToString(const Color& color) {
  switch (color) {
    case BLACK:
      return "B";
    case WHITE:
      return "W";
    case EMPTY:
      return "E";
    default:
      return "U";
  }
}

}  // namespace

void Run(size_t seed, int thread_id, NNInterface* nn_interface,
         GameRecorder* game_recorder, GoExploitReuseBuffer* reuse_buffer,
         std::string logfile, SPConfig config) {
  FileSink sink(logfile.c_str());
  Probability probability(seed);
  int num_games_played = 0;
  MoveSelManager move_sel_manager(
      selfplay::kNnMctsBonus | selfplay::kKldPenalty, config.calibration);

  // Main loop.
  while (true) {
    // Populate initial state either from seen states or s_0.
    InitState init_state =
        GetInitState(probability, reuse_buffer, config.use_seen_state_prob,
                     num_games_played, config.sgfpos);
    if (init_state.kind == InitState::Kind::kHandicap) {
      // Replace the fixed handicap komi with the net's estimate of fair komi.
      // Probe once at the fixed komi (in-distribution); the score head is from
      // the side to move's (white's) perspective and includes komi, so
      // fair komi = komi - E[score].
      const float probe_komi = init_state.board.komi();
      Game probe_game(init_state.board, init_state.last_moves,
                      init_state.move_num);
      NNInferResult probe = nn_interface->LoadAndGetInference(
          thread_id, probe_game, init_state.color_to_move, probability);
      float score_est = 0.0f;
      for (int i = 0; i < constants::kNumScoreLogits; ++i) {
        score_est +=
            probe.score_probs[i] * (i - constants::kScoreInflectionPoint + .5f);
      }
      init_state.board.SetKomi(std::floor(probe_komi - score_est) + 0.5f);
      LOG_TO_SINK(INFO, sink)
          << "Handicap komi probe: probe_komi=" << probe_komi
          << "  E[score]=" << score_est << "  komi=" << init_state.board.komi();
    }
    const bool force_full_search_first_move =
        init_state.first_move_behavior == FirstMoveBehavior::kForceFullSearch;
    const bool disable_sampling =
        init_state.first_move_behavior != FirstMoveBehavior::kSample;
    const int init_mv_num = init_state.move_num;

    // ForkManager for fresh games only (kEmpty, kHandicap, kCorner).
    const bool is_fresh_game = init_state.kind == InitState::Kind::kEmpty ||
                               init_state.kind == InitState::Kind::kHandicap ||
                               init_state.kind == InitState::Kind::kCorner;

    // Game state.
    Game game(init_state.board, init_state.last_moves, init_mv_num);
    Color color_to_move = init_state.color_to_move;

    // Node table for MCTS.
    std::unique_ptr<NodeTable> node_table = std::make_unique<MctsNodeTable>();

    // Search Tree.
    TreeNode* root_node = node_table->GetOrCreate(
        game.board().hash(), color_to_move, /*is_terminal=*/false);

    // Aggregate Info for each move.
    std::vector<MoveSearchRecord> move_infos;

    // Post-search root_q_outcome of every move so far, from black's
    // perspective. Used to decide whether the game is decided (KataGo
    // reduceVisits).
    std::vector<float> black_root_q_outcomes;

    // Whether to log full MCTS search trees.
    bool const log_mcts_trees = probability.Uniform() < kLogFullTreeProb;

    // Starting positions throughout game.
    PositionsForRegret positions_for_regret;

    // Number of moves for which to sample directly from the policy.
    // kPlay/kForceFullSearch disable raw policy sampling.
    // For mid-game positions, the cap decays with a half-life of 40 moves so
    // that late-game restarts do less raw-policy sampling. Corner openings keep
    // the full cap.
    int const max_raw_policy_moves =
        init_state.kind == InitState::Kind::kCorner
            ? kMaxNumRawPolicyMoves
            : std::round(kMaxNumRawPolicyMoves *
                         std::pow(0.5f, init_state.move_num / 40.0f));
    // Empty and corner games: Exp-length opening, light plies then policy
    // plies (see kOpeningPlyScale).
    const bool new_opening = init_state.kind == InitState::Kind::kEmpty ||
                             init_state.kind == InitState::Kind::kCorner;
    int const num_moves_raw_policy =
        !disable_sampling && max_raw_policy_moves > 0 &&
                probability.Uniform() < kOpeningExploreProb
            ? (new_opening
                   ? static_cast<int>(std::floor(probability.Exponential() *
                                                 kOpeningPlyScale))
                   : RandRange(probability.prng(), 0, max_raw_policy_moves + 1))
            : 0;
    int const num_light_opening_moves =
        new_opening ? NumLightOpeningMoves(num_moves_raw_policy) : 0;
    int const num_policy_opening_moves =
        num_moves_raw_policy - num_light_opening_moves;
    // kOsc sgfpos starts: no down-bad reduction for the first kSgfPosOscPlies.
    const bool is_osc_start =
        init_state.sgfpos_index >= 0 &&
        config.sgfpos[init_state.sgfpos_index].type == SgfPos::Type::kOsc;
    const auto max_opening_tau_width =
        num_moves_raw_policy == 0 ? 1.0f : 1.0f / (2 * num_moves_raw_policy);
    const auto tau_opening =
        1.0f + probability.Uniform() * max_opening_tau_width;
    LOG_TO_SINK(INFO, sink)
        << "\nNEW GAME  Kind=" << ToString(init_state.kind)
        << "  StartMove=" << init_state.move_num
        << "  Color=" << ToString(color_to_move)
        << "  Komi=" << init_state.board.komi()
        << "  Raw Policy Moves=" << num_moves_raw_policy
        << "  Tau Opening=" << tau_opening
        << (new_opening ? "  Light Opening Moves=" +
                              std::to_string(num_light_opening_moves)
                        : "")
        << (init_state.sgfpos_index >= 0
                ? "  SgfPos=" + config.sgfpos[init_state.sgfpos_index].id
                : "")
        << (init_state.kind == InitState::Kind::kCorner
                ? "  Corner Moves=" +
                      [&]() {
                        std::stringstream ss;
                        for (const Move& m : init_state.last_moves) {
                          if (m.loc != kNoopLoc) ss << m.loc;
                        }
                        return ss.str();
                      }()
                : "")
        << (init_state.fork_kind.has_value()
                ? "  ForkKind=" + ToString(*init_state.fork_kind) +
                      "  Starting Position\n" +
                      game::ToString(init_state.board.position())
                : "");

    // Begin Search.
    int search_dur_avg = 0;
    int search_dur_ema = 0;

    // Uncertainty tracking (v_err = MCTS-aggregated NN uncertainty estimate).
    float uncertainty_avg = 0, uncertainty_ema = 0;
    float uncertainty_min = std::numeric_limits<float>::max();
    float uncertainty_max = std::numeric_limits<float>::lowest();

    // |NN_util - MCTS_util| tracking.
    float diff_avg = 0, diff_ema = 0;
    float diff_min = std::numeric_limits<float>::max();
    float diff_max = std::numeric_limits<float>::lowest();

    // Pre-search variance (v_outcome_var from tree reuse) tracking.
    float var_avg = 0, var_ema = 0;
    float var_min = std::numeric_limits<float>::max();
    float var_max = std::numeric_limits<float>::lowest();

    // Over-search multiplier tracking.
    float sel_mult_avg = 0, sel_mult_ema = 0, select_move_prob_base_avg = 0,
          select_move_prob_avg = 0;

    // Early Stopping tracking.
    float visits_full_avg = 0, visits_fast_avg = 0;

    std::optional<mcts::BiasCache> bias_cache_storage;
    mcts::BiasCache* bias_cache = nullptr;
    if (config.bias_cache_lambda > 0.0f) {
      bias_cache_storage.emplace(config.bias_cache_alpha,
                                 config.bias_cache_lambda);
      bias_cache = &bias_cache_storage.value();
    }
    const bool use_puct_fast_search =
        probability.Uniform() < kPuctFastSearchProb;
    const float fast_move_noise_scaling = probability.Uniform() / 1.4f;
    const float fast_move_gumbel_k = [&]() {
      // as k increases, search gets weaker.
      int num_rounds = std::log2(config.default_params.k);
      int min_k = 1ull << num_rounds;
      return RandRange(probability.prng(), min_k, config.default_params.k + 1);
    }();
    const float fast_move_root_fpu = probability.Uniform() * 0.1f;
    GumbelEvaluator gumbel_evaluator(nn_interface, thread_id, bias_cache);
    ForkManager fork_manager(config.fork_params, reuse_buffer,
                             &gumbel_evaluator, probability,
                             /*started_from_forced_search=*/!is_fresh_game);
    while (IsRunning() && !game.IsGameOver() &&
           game.num_moves() < config.max_moves) {
      auto round_start = std::chrono::steady_clock::now();
      // Choose n, k = 1 if we have not reached `num_moves_raw_policy` number of
      // moves.
      // Choose n, k = kDownBadParams if we are down bad.
      bool const sampling_raw_policy = game.num_moves() < num_moves_raw_policy;
      // How far past the down bad threshold the game is, in [0, 1] (KataGo
      // reduceVisits, play.cpp): if the same side is winning by more than
      // |kDownBadThreshold| in each of the last kNumDownBadMovesThreshold root
      // values, this is (least extreme |q| - .9) / .1. Otherwise 0.
      float const down_bad_past =
          (is_osc_start && game.num_moves() < kSgfPosOscPlies)
              ? 0.0f
              : [&black_root_q_outcomes]() {
                  const size_t num_qs = black_root_q_outcomes.size();
                  if (num_qs < kNumDownBadMovesThreshold) {
                    return 0.0f;
                  }
                  float min_q = 1.0f, max_q = -1.0f;
                  for (size_t i = num_qs - kNumDownBadMovesThreshold;
                       i < num_qs; ++i) {
                    min_q = std::min(min_q, black_root_q_outcomes[i]);
                    max_q = std::max(max_q, black_root_q_outcomes[i]);
                  }
                  const float signed_most_extreme =
                      std::min(std::max(min_q, -max_q), 1.0f);
                  const float threshold = -kDownBadThreshold;
                  return std::max(0.0f, (signed_most_extreme - threshold) /
                                            (1.0f - threshold));
                }();
      bool const is_either_down_bad = down_bad_past > 0.0f;
      // KataGo's visitReductionProp: 0 at the threshold, 1 at |q| = 1.
      float const down_bad_reduction = down_bad_past * down_bad_past;

      // NN Stats.
      float qz_nn = root_node->init_outcome_est;
      float score_nn = root_node->init_score_est;

      // Pre-search stats (from tree reuse).
      int n_pre = N(root_node);
      float q_pre = V(root_node);
      float qz_pre = VOutcome(root_node);
      float var_pre = n_pre < 3 ? 0.0f : root_node->v_outcome_var;
      float pre_kld = root_node->n >= 1
                          ? ComputeKLD(ComputeImprovedPolicy(root_node, 0),
                                       root_node->move_probs)
                          : 0.0f;
      const bool apply_sel_mult = config.sel_mult_base > 0.0f;
      const float q_canonical = qz_pre == 0.0f ? qz_nn : qz_pre;
      // |NN-MCTS| pre-search: zero when root is uninitialized (n_pre==0).
      const float nn_mcts_diff_pre = n_pre > 0 ? std::abs(qz_nn - q_pre) : 0.0f;
      const MoveSelResult sel = move_sel_manager.Compute(
          n_pre, std::sqrt(var_pre), pre_kld, nn_mcts_diff_pre, q_canonical,
          config.sel_mult_scale_factor);
      const float sel_mult_modifier = sampling_raw_policy ? 1.0f : sel.modifier;
      const float sel_mult =
          apply_sel_mult ? (config.sel_mult_base * sel_mult_modifier) : 1.0f;

      // Probability of selecting a move for training, scaled by sel_mult.
      // If we are not down bad, this is a base probability of
      // `kMoveSelectedForTrainingProb`. If we are down bad, then we anneal our
      // selection probability towards kDownBadMinSelectWeight of that, as
      // KataGo anneals its training weight: at |q| = .95 the probability is
      // multiplied by .775, at .99 by .271, at 1 by .1.
      auto const [select_move_prob, select_move_prob_base] =
          [sampling_raw_policy, down_bad_reduction,
           sel_mult]() -> std::pair<float, float> {
        if (sampling_raw_policy) {
          return {0.0f, 0.0f};
        }
        const float base =
            (1.0f - down_bad_reduction * (1.0f - kDownBadMinSelectWeight)) *
            kMoveSelectedForTrainingProb;
        return {base * sel_mult, base};
      }();

      // Probability of over-searching this move, if selected for training.
      float const over_search_prob = [sampling_raw_policy, is_either_down_bad,
                                      &root_node]() {
        if (sampling_raw_policy || is_either_down_bad) {
          return 0.0f;
        }
        if (root_node == nullptr) {
          return kOverSearchNodeProb;
        }

        constexpr float kBaseStdDev = 0.15;
        const float v = VOutcome(root_node);
        const float std = root_node->v_outcome_var == 0.0
                              ? kBaseStdDev
                              : std::sqrt(root_node->v_outcome_var);
        const float cv = std::clamp((1.0f - std::abs(v)) / 0.8f, 0.0f, 1.0f);
        const float cstd = std / kBaseStdDev;
        return std::min(kOverSearchNodeProb, cv * cstd * kOverSearchNodeProb);
      }();

      // Visit count cap for trainable moves. If we are not down bad, then we
      // return the default. Otherwise, we anneal n from selected_n towards
      // default_n as KataGo anneals its visits: n = selected_n -
      // down_bad_reduction * (selected_n - default_n). k stays at the selected
      // k unless n drops below kDownBadSmallNThreshold.
      GumbelParams const trainable_gumbel_params = [&config, is_either_down_bad,
                                                    down_bad_reduction]() {
        if (!is_either_down_bad) {
          return config.selected_params;
        }

        int n = std::round(config.selected_params.n -
                           down_bad_reduction * (config.selected_params.n -
                                                 config.default_params.n));
        int k = n < kDownBadSmallNThreshold ? kDownBadSmallK
                                            : config.selected_params.k;
        return GumbelParams{n, k};
      }();

      // Force full search on the first move of a regret-game restart.
      bool const force_first_move =
          force_full_search_first_move && game.num_moves() == 0;
      bool const is_move_selected_for_training =
          force_first_move || probability.Uniform() < select_move_prob;
      bool const is_move_over_search =
          (probability.Uniform() < over_search_prob &&
           is_move_selected_for_training && false);
      bool const early_stopping_enabled =
          !is_move_over_search && config.early_stopping_enabled;
      float vfs_anchor_used = -1.0f;
      auto const [gumbel_n, gumbel_k, noise_scaling] = [&]() {
        int gumbel_n, gumbel_k;
        float noise_scaling = 1.0f;
        if (force_first_move) {
          gumbel_n = config.selected_params.n;
          gumbel_k = config.selected_params.k;
        } else if (sampling_raw_policy) {
          gumbel_n = 1;
          gumbel_k = 1;
        } else if (is_move_selected_for_training) {
          gumbel_n = trainable_gumbel_params.n;
          gumbel_k = trainable_gumbel_params.k;
        } else {
          gumbel_n =
              config.variable_fast_search
                  ? VfsRequest(n_pre, config.default_params.n, &vfs_anchor_used)
                  : config.default_params.n;
          gumbel_k = fast_move_gumbel_k;
          noise_scaling = fast_move_noise_scaling;
        }

        return std::make_tuple(gumbel_n, gumbel_k, noise_scaling);
      }();

      float const tau = [&game, num_moves_raw_policy]() {
        static constexpr float kMaxTau = 0.8f;
        static constexpr float kMinTau = 0.2f;
        static constexpr int kHalfLife = 19;
        int const num_non_sample_moves =
            game.num_moves() - num_moves_raw_policy;
        float const lambda = std::log(2) / kHalfLife;
        return std::min(
            std::max(kMaxTau * std::exp(-lambda * num_non_sample_moves),
                     kMinTau),
            kMaxTau);
      }();

      // Run and Profile Search.
      auto begin = std::chrono::steady_clock::now();
      GumbelResult gumbel_res = [&]() {
        if (sampling_raw_policy && game.num_moves() < num_light_opening_moves) {
          // Light ply: kLightOpeningK Gumbel candidates, one visit each.
          GumbelResult res = gumbel_evaluator.SearchRoot(
              probability, game, node_table.get(), root_node, color_to_move,
              GumbelSearchParams::Builder()
                  .set_n(kLightOpeningK)
                  .set_k(kLightOpeningK)
                  .set_flat(true)
                  .set_tau(tau)
                  .set_nonroot_var_scale_prior_visits(
                      config.nonroot_var_scale_prior_visits)
                  .build());
          // Sample a searched move by the opening weight of its Q.
          absl::InlinedVector<std::pair<int, float>,
                              constants::kMaxMovesPerPosition>
              weights;
          float total = 0.0f;
          for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
            if (NAction(root_node, a) == 0) continue;
            const float w =
                OpeningWeight((QOutcome(root_node, a) + 1.0f) / 2.0f);
            weights.push_back({a, w});
            total += w;
          }
          float u = probability.Uniform() * total;
          for (const auto& [a, w] : weights) {
            res.mcts_move = game::AsLoc(a);
            if ((u -= w) <= 0.0f) break;
          }
          return res;
        }
        if (sampling_raw_policy && new_opening) {
          // Empty/corner policy plies: temperature decays linearly from
          // 1 + 1/n2 on the first policy ply to 1 on the last.
          const float t0 = 1.0f + 1.0f / num_policy_opening_moves;
          const int j = game.num_moves() - num_light_opening_moves;
          const float temp = t0 + (1.0f - t0) * j /
                                      static_cast<float>(std::max(
                                          num_policy_opening_moves - 1, 1));
          return gumbel_evaluator.Sample(probability, game, root_node,
                                         color_to_move, temp);
        }
        if (sampling_raw_policy) {
          const float opening_temp = tau_opening;
          GumbelResult res = gumbel_evaluator.Sample(
              probability, game, root_node, color_to_move, opening_temp);
          for (int i = 0; i < kMaxEdgeResamples; ++i) {
            const Loc mv = res.mcts_move;
            if (mv == kPassLoc) break;
            const int line = std::min({mv.i, mv.j, BOARD_LEN - 1 - mv.i,
                                       BOARD_LEN - 1 - mv.j}) +
                             1;
            const float p_resample = line == 1   ? kFirstLineResampleProb
                                     : line == 2 ? kSecondLineResampleProb
                                                 : 0.0f;
            if (p_resample == 0.0f ||
                res.pi_improved[mv] >= kEdgeResamplePriorMin ||
                probability.Uniform() >= p_resample) {
              break;
            }
            res = gumbel_evaluator.Sample(probability, game, root_node,
                                          color_to_move, opening_temp);
          }
          return res;
        }
        if (gumbel_n == 0) {
          // Variable fast search requested no visits.
          return gumbel_evaluator.SampleFromTree(probability, game, root_node,
                                                 color_to_move, tau);
        }
        return is_move_selected_for_training || !use_puct_fast_search
                   ? gumbel_evaluator.SearchRoot(
                         probability, game, node_table.get(), root_node,
                         color_to_move,
                         GumbelSearchParams::Builder()
                             .set_n(gumbel_n)
                             .set_k(gumbel_k)
                             .set_noise_scaling(noise_scaling)
                             .set_early_stopping_enabled(early_stopping_enabled)
                             .set_over_search_enabled(is_move_over_search)
                             .set_tau(tau)
                             .set_nonroot_var_scale_prior_visits(
                                 config.nonroot_var_scale_prior_visits)
                             .build())
                   : gumbel_evaluator.SearchRootPuct(
                         probability, game, node_table.get(), root_node,
                         color_to_move, gumbel_n,
                         PuctParams::Builder()
                             .set_kind(
                                 PuctRootSelectionPolicy::kVisitCountSample)
                             .set_c_puct(1.05f)
                             .set_c_puct_visit_scaling(0.28f)
                             .set_c_puct_v_2(0.0f)
                             .set_tau(tau)
                             .set_root_fpu(fast_move_root_fpu)
                             .build());
      }();
      auto end = std::chrono::steady_clock::now();

      // Post Search Statstics.
      int n_post = N(root_node);
      float q_post = V(root_node);
      float root_q_outcome = VOutcome(root_node);
      float root_score = Score(root_node);
      float var_post = n_post < 3 ? 0.0f : root_node->v_outcome_var;
      float post_kld = root_node->n >= 1
                           ? ComputeKLD(ComputeImprovedPolicy(root_node, 0),
                                        root_node->move_probs)
                           : 0.0f;
      const std::string v_histogram = VCategoricalHistogram(root_node);

      Loc nn_move = gumbel_res.nn_move;
      Loc move = gumbel_res.mcts_move;

      int nn_move_n = NAction(root_node, nn_move);
      float nn_util_est = root_node->init_util_est;
      float nn_move_q = Q(root_node, nn_move);
      float nn_move_qz = QOutcome(root_node, nn_move);

      int move_n = NAction(root_node, move);
      float move_q = Q(root_node, move);
      float move_qz = QOutcome(root_node, move);

      // Bias cache adjustment for this root (read-only, no update).
      float obs_bias =
          bias_cache != nullptr ? bias_cache->Fetch(root_node) : 0.0f;
      float nn_util_adj = nn_util_est - obs_bias;

      // Per-move uncertainty and NN/MCTS divergence (pre-search, via tree
      // reuse).
      float node_uncertainty = root_node->v_err;
      float nn_mcts_diff = std::abs(nn_util_est - q_pre);

      // Update tracking data structures.
      float prior_entropy = 0.0f;
      for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
        float p = root_node->move_probs[a];
        if (p > 0.0f) prior_entropy -= p * std::log(p);
      }
      MoveSearchStats move_stats =
          MoveSearchStats::Builder()
              .sampled_raw_policy(sampling_raw_policy)
              .nn_q(nn_util_est)
              .mcts_q(q_pre)
              .nn_mcts_diff(nn_mcts_diff_pre)
              .v_outcome_stddev(std::sqrt(var_pre))
              .prior_entropy(prior_entropy)
              .nn_uncertainty(node_uncertainty)
              .kld(post_kld)
              .pre_kld(pre_kld)
              .sel_mult_modifier(sel_mult_modifier)
              .sel_mult_modifier_weight(select_move_prob_base /
                                        kMoveSelectedForTrainingProb)
              .visit_count_pre(static_cast<float>(n_pre))
              .build();
      MoveSearchRecord move_info =
          MoveSearchRecord::Builder()
              .mcts_pi(gumbel_res.pi_improved)
              .move_trainable(is_move_selected_for_training)
              .root_q_outcome(root_q_outcome)
              .root_score(root_score)
              .kld(gumbel_res.kld)
              .root(log_mcts_trees ? root_node : nullptr)
              .mcts_value_dist(mcts::VCategorical(root_node))
              .move_stats(move_stats)
              .build();
      move_infos.push_back(move_info);
      positions_for_regret.push_back({color_to_move, game.board(), move,
                                      nn_util_est, q_post,
                                      /*is_eligible=*/move_n != 0});
      black_root_q_outcomes.push_back(color_to_move == BLACK ? root_q_outcome
                                                             : -root_q_outcome);

      // Fork before playing the move (ForkManager sees the pre-move board).
      fork_manager.MaybeFork(
          game,
          ForkManager::MoveData{game.board(), color_to_move, move, nn_util_est,
                                q_post, Score(root_node),
                                /*is_eligible=*/move_n != 0},
          probability);

      // Play move, and calculate PA regions if we hit a checkpoint.
      game.PlayMove(move, color_to_move);
      if (std::find(std::begin(kComputePAMoveNums),
                    std::end(kComputePAMoveNums),
                    game.num_moves()) != std::end(kComputePAMoveNums)) {
        game.CalculatePassAliveRegions();
      }
      color_to_move = OppositeColor(color_to_move);

      // Advance to next root.
      TreeNode* next_root = root_node->children[move];
      if (!next_root) {
        // this is possible if we draw directly from policy, or if pass is the
        // only legal move found in search.
        next_root = node_table->GetOrCreate(game.board().hash(), color_to_move,
                                            game.IsGameOver());
      }

      // Store root for tree logging if enabled.
      int num_nodes_reaped = 0, reap_time_us = 0;
      if (!log_mcts_trees) {
        auto reap_begin = std::chrono::steady_clock::now();
        num_nodes_reaped = node_table->Reap(next_root);
        auto reap_end = std::chrono::steady_clock::now();
        reap_time_us = std::chrono::duration_cast<std::chrono::microseconds>(
                           reap_end - reap_begin)
                           .count();
      }
      root_node = next_root;

      // Reap Bias Cache.
      int num_bias_cache_entries_pruned = 0;
      if (bias_cache != nullptr) {
        num_bias_cache_entries_pruned = bias_cache->PruneUnused();
      }

      // Add to seen state buffer.
      float add_init_state_prob = [](float root_q) {
        // Adds states with sharper V values with lower probability. According
        // to these rules:
        // - Any |V| > 0.9 is added with probability 0.
        // - Any V where 0.5 < |V| <= 0.9 is penalized linearly, according to
        // the formula
        //   (0.9 - |V|) / 0.4
        static constexpr float kMaxVToAdd = 0.9;
        static constexpr float kMinVToAnneal = 0.5;

        if (std::abs(root_q) > kMaxVToAdd) {
          return 0.0f;
        } else if (std::abs(root_q) <= kMinVToAnneal) {
          return kAddSeenStateProb;
        }

        float penalty =
            (kMaxVToAdd - std::abs(root_q)) / (kMaxVToAdd - kMinVToAnneal);
        float p = penalty * kAddSeenStateProb;
        return p;
      }(root_q_outcome);

      auto search_dur =
          std::chrono::duration_cast<std::chrono::milliseconds>(end - begin)
              .count();
      search_dur_avg = (search_dur_avg * (game.num_moves() - 1) + search_dur) /
                       game.num_moves();
      search_dur_ema = search_dur_ema == 0
                           ? search_dur
                           : (0.75 * search_dur_ema + .25 * search_dur);

      uncertainty_avg =
          (uncertainty_avg * (game.num_moves() - 1) + node_uncertainty) /
          game.num_moves();
      uncertainty_min = std::min(uncertainty_min, node_uncertainty);
      uncertainty_max = std::max(uncertainty_max, node_uncertainty);
      uncertainty_ema =
          uncertainty_ema == 0
              ? node_uncertainty
              : (0.75f * uncertainty_ema + 0.25f * node_uncertainty);

      diff_avg =
          (diff_avg * (game.num_moves() - 1) + nn_mcts_diff) / game.num_moves();
      diff_min = std::min(diff_min, nn_mcts_diff);
      diff_max = std::max(diff_max, nn_mcts_diff);
      diff_ema = diff_ema == 0 ? nn_mcts_diff
                               : (0.75f * diff_ema + 0.25f * nn_mcts_diff);

      var_avg = (var_avg * (game.num_moves() - 1) + var_pre) / game.num_moves();
      var_min = std::min(var_min, var_pre);
      var_max = std::max(var_max, var_pre);
      var_ema = var_ema == 0 ? var_pre : (0.75f * var_ema + 0.25f * var_pre);

      sel_mult_avg =
          (sel_mult_avg * (game.num_moves() - 1) + sel_mult) / game.num_moves();
      sel_mult_ema = sel_mult_ema == 0
                         ? sel_mult
                         : (0.75f * sel_mult_ema + 0.25f * sel_mult);
      select_move_prob_base_avg =
          (select_move_prob_base_avg * (game.num_moves() - 1) +
           select_move_prob_base) /
          game.num_moves();
      select_move_prob_avg =
          (select_move_prob_avg * (game.num_moves() - 1) + select_move_prob) /
          game.num_moves();

      auto round_end = std::chrono::steady_clock::now();
      auto round_dur = std::chrono::duration_cast<std::chrono::milliseconds>(
                           round_end - round_start)
                           .count();
      auto mv_to_string = [](const game::Loc& move) {
        return ("ABCDEFGHIJKLMNOPQRS"[move.j]) + std::to_string(move.i);
      };

      if (thread_id % kShouldLogShard == 0) {
        std::string root_color = ToString(OppositeColor(color_to_move));
        std::stringstream s;
        s << "\n----- Move " << game.num_moves() << " | Abs Move "
          << (game.num_moves() + game.init_mv_num()) << " -----\n";
        s << "N=" << gumbel_n << "  K=" << gumbel_k
          << "  Select Move Prob=" << select_move_prob
          << "  Avg(Adj)=" << select_move_prob_avg
          << "  Avg(Base)=" << select_move_prob_base_avg
          << "  Add Init State Prob=" << add_init_state_prob
          << "  Trainable=" << is_move_selected_for_training
          << "  Early Stopping=" << early_stopping_enabled
          << "  Over Search=" << is_move_over_search
          << "  Visits=" << gumbel_res.visits << "  Tau=" << tau
          << "  NoiseScaling=" << noise_scaling
          << "  PUCT Fast Search=" << use_puct_fast_search
          << "  PUCT Root FPU=" << fast_move_root_fpu
          << "  VfsA=" << vfs_anchor_used << "\n";
        s << "Last 5 Moves: " << game.move(game.num_moves() - 5) << "  "
          << game.move(game.num_moves() - 4) << "  "
          << game.move(game.num_moves() - 3) << "  "
          << game.move(game.num_moves() - 2) << "  "
          << game.move(game.num_moves() - 1) << "\n";
        s << "(" << root_color << ") NN Stats\n  Q = " << nn_util_est
          << "  Qadj = " << nn_util_adj << "  Qz = " << qz_nn
          << "\n  Score = " << score_nn << "\n";
        s << "(" << root_color << ") Pre-Search Stats\n  N = " << n_pre
          << "\n  Q = " << q_pre << "\n  Qz = " << qz_pre << "\n";
        s << "(" << root_color << ") Post-Search Stats\n  N = " << n_post
          << "\n  Q = " << q_post << "\n  Qz = " << root_q_outcome
          << "\n  adj = " << obs_bias << "\n";
        s << "(" << ToString(root_node->color_to_move)
          << ") Next Root  N=" << root_node->n << "  Q=" << root_node->v
          << "  Qz=" << root_node->v_outcome
          << "  Score=" << root_node->init_score_est << "\n";
        s << "Pre-KLD=" << pre_kld << "  Post-KLD=" << post_kld
          << "  Gumbel-KLD=" << gumbel_res.kld << "\n";
        s << "Uncertainty=" << node_uncertainty << "  Avg=" << uncertainty_avg
          << "  Min=" << uncertainty_min << "  Max=" << uncertainty_max
          << "  EMA=" << uncertainty_ema << "\n";
        s << "|NN-MCTS|=" << nn_mcts_diff << "  Avg=" << diff_avg
          << "  Min=" << diff_min << "  Max=" << diff_max
          << "  EMA=" << diff_ema << "\n";
        s << "Std(pre)=" << std::sqrt(var_pre)
          << "  Std(post)=" << std::sqrt(var_post) << "  Var(pre)=" << var_pre
          << "  Var(post)=" << var_post << "  Avg=" << var_avg
          << "  Min=" << var_min << "  Max=" << var_max << "  EMA=" << var_ema
          << "\n";
        s << "SelMult=" << sel_mult << "  Base=" << config.sel_mult_base
          << "  Modifier=" << sel_mult_modifier << "  AdjQ=" << sel.sel_q_adjust
          << "  Bonus=" << sel.sel_bonus << "  Penalty=" << sel.sel_penalty
          << "  StdBonus=" << sel.sel_std_bonus << "  StdAdj=" << sel.std_adj
          << "  StdPenalty=" << sel.sel_std_penalty
          << "  KldPenalty=" << sel.sel_kld_penalty
          << "  NnMctsBonus=" << sel.sel_nn_mcts_bonus
          << "  Avg=" << sel_mult_avg << "  EMA=" << sel_mult_ema << "\n";
        s << "Raw NN Move=" << mv_to_string(nn_move) << "\n  n = " << nn_move_n
          << "\n  q = " << nn_move_q << "\n  qz = " << nn_move_qz << "\n";
        s << "Gumbel Move=" << mv_to_string(move) << "\n  n = " << move_n
          << "\n  q = " << move_q << "\n  qz = " << move_qz << "\n";
        if (!gumbel_res.child_stats.empty()) {
          s << "Considered Moves:\n";
          for (const ChildStats& mv_stats : gumbel_res.child_stats) {
            s << "  " << mv_to_string(mv_stats.move)
              << "  p=" << absl::StrFormat("%.3f", mv_stats.prob)
              << "  p'=" << absl::StrFormat("%.3f", mv_stats.improved_policy)
              << "  n=" << absl::StrFormat("%d", mv_stats.n)
              << "  q=" << absl::StrFormat("%.3f", mv_stats.q)
              << "  qz=" << absl::StrFormat("%.3f", mv_stats.qz)
              << "  std=" << absl::StrFormat("%.3f", std::sqrt(mv_stats.var))
              << "  score=" << absl::StrFormat("%.3f", mv_stats.score) << "\n";
          }
        }
        s << "MCTS Value:\n" << v_histogram << "\n";
        s << "Board:\n" << game.board() << "\n";
        s << "Nodes Reaped=" << num_nodes_reaped
          << "  Reap Time=" << reap_time_us
          << "us  Bias Cache Reaped=" << num_bias_cache_entries_pruned << "\n";
        s << "Search Took " << search_dur << "ms  Average=" << search_dur_avg
          << "ms  EMA=" << search_dur_ema << "ms  Search (incl. overhead) Took "
          << round_dur << "ms\n";

        LOG_TO_SINK(INFO, sink) << s.str();
      }
    }

    nn_interface->UnregisterThread(thread_id);
    if (!IsRunning()) break;

    game.WriteResult();
    ++num_games_played;

    LOG_TO_SINK(INFO, sink) << "Black Score=" << game.result().bscore
                            << "  White Score=" << game.result().wscore;

    fork_manager.FinalizeGame(game, probability);

    auto begin = std::chrono::high_resolution_clock::now();
    const std::string start_note = absl::StrCat(
        "start=", ToString(init_state.kind),
        " start_move=", init_state.move_num, " first_move=",
        init_state.first_move_behavior == FirstMoveBehavior::kSample ? "sample"
        : init_state.first_move_behavior == FirstMoveBehavior::kPlay
            ? "play"
            : "full_search",
        init_state.fork_kind.has_value()
            ? " fork=" + ToString(*init_state.fork_kind)
            : "",
        init_state.sgfpos_index >= 0
            ? " sgfpos=" + config.sgfpos[init_state.sgfpos_index].id
            : "",
        new_opening
            ? absl::StrCat(" light_opening_moves=", num_light_opening_moves)
            : "",
        " raw_policy_moves=", num_moves_raw_policy);
    game_recorder->RecordGame(thread_id, init_state.board, game, move_infos,
                              start_note);
    auto end = std::chrono::high_resolution_clock::now();

    LOG_TO_SINK(INFO, sink)
        << "Recording Game Took "
        << std::chrono::duration_cast<std::chrono::microseconds>(end - begin)
               .count()
        << "us";

    // Threads start off auto-registered, so doing this at the beginning of the
    // loop is incorrect.
    nn_interface->RegisterThread(thread_id);
  }
}

void SignalStop() { running.store(false, std::memory_order_release); }

bool IsRunning() { return running.load(std::memory_order_acquire); }

}  // namespace selfplay

#undef LOG_TO_SINK
