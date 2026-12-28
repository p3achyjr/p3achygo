// 2026-12-03 (user) root-allocation study: Gumbel top-k sampling is kept, the
// root visit allocation varies. Budget 400 new visits, k = 16. Per position,
// six arms, each on its own rebuilt seed tree (as lcb_study: PUCT seed of the
// position's real n_pre via --size_file, salt per chunk; size 0 = fresh tree)
// with its own BiasCache(0.8, 0.3) + evaluator, and the same Gumbel RNG seed
// SeedFor(run_seed, idx, 2) (= lcb_study S400), so every arm samples the same
// top-k:
//   0 sh       production sequential halving (SearchRoot, Params(400)); pick =
//   its mcts_move (last survivor). 1 puct     PUCT over the top-k, root FPU
//   reduction 0 (unvisited child value = root->v), prior renormalized over the
//              top-k, c = 1 + 0.45 ln((N+500)/500), N = top-k child visits;
//              pick = most visited.
//   2 seedpuct 5 visits to each top-k child round-robin (80), then as puct;
//   pick = most visited. 3 seedttts as 2, then TTTS; 4 ttts: TTTS from the
//   start. TTTS = "Folding in the prior" doc: p = 0.98 pk + 0.02/K,
//              P(best)_a ~ p_a^0.25 exp(-sum_{b: q_b > q_a} (q_b - q_a)^2 / (2
//              (se_a^2 + se_b^2))), se = 1.48 x treesnap median settling error
//              at the child's visit count (8 .074, 32 .058, 128 .044, 512 .028;
//              log-log interpolation, end slopes extrapolated); unvisited: q =
//              root->v, se = 0.25. Leader ~ P(best); with prob 0.5 the leader,
//              else challenger ~ P(best) without the leader. RNG
//              SeedFor(run_seed, idx, 7). pick = argmax P(best).
//   5 pip      greedy pi(1-pi): pi = softmax over top-k of logit + (50 + 2
//   ln(WinnerVisits(400,16)+1)) q_norm(completed Q),
//              pw = 0.75 pi + 0.25 pk, gain = pw (1 - pw) ((N+1)^-0.6 -
//              (N+2)^-0.6); pick = Gumbel argmax.
//   6 seedpip  as 2 (5 visits per top-k child), then as pip; pick = Gumbel
//   argmax. 7 sh2pip   (2026-12-04) production sequential halving rounds 1-2
//   (16 x round(400/64)=6, 8 x round(400/32)=13 = 200 visits,
//              round-robin in score order, survivors = top half by g + logit +
//              (50 + MaxN(root)) Q, as SearchRoot), then pip over all 16 for
//              the rest; 8 sh3pip: rounds 1-3 (+ 4 x 25 = 300), then pip. pick
//              = Gumbel argmax.
//   9 puctfull (2026-12-04) SearchRootPuct over all legal moves, n 400, root
//   FPU 0.1, other PuctParams defaults, pick = LCB
//              with lcb_min_visit_frac 0.1 (tournament); target/mask over all
//              legal moves.
//  10 seeducb  (2026-12-22 user) as 2 (5 visits per top-k child), then UCB1
//  over the top-k: argmax q01 + sqrt(2 ln N / n),
//              q01 = (Q + 1.1) / 2.2 (q_norm), N = top-k child visits; pick =
//              most visited.
//  11-13 seedmix50/75/90 (2026-12-22 user) as 2 (5 visits per top-k child),
//  then track a mixed visit share over the top-k:
//              t = w psi + (1 - w) s, w = .50/.75/.90. psi = TTTS visit
//              probability from P(best) (arm 3/4 rule): psi_a = .5 P_a + .5
//              sum_{l != a} P_l P_a / (1 - P_l). s = pip optimal share, s_a ~
//              (pw_a (1 - pw_a))^(1/1.6) (pw as arm 5; exponent 1/(1 + 2
//              gamma), gamma .3). Visit argmax t_a (N + 1) - n_a, N = top-k
//              child visits. pick = Gumbel argmax.
// TTTS FPU (2026-12-04 user): --ttts_fpu f >= 0: unvisited q = root->v - f *
// sqrt(prior mass of visited candidates) (PUCT's
//   v_fpu form, search_policy.h; root->v is not updated during
//   SearchRootAlloc), --ttts_se_unvisited (default .25).
// TTTS flags (2026-12-04 tau sweep): --ttts_tau, --ttts_k (362 = all legal
// moves), --ttts_logit_prior (prior term
//   tau * logit, no uniform floor; = tau * log p up to a constant when
//   move_probs = softmax(logits) over legal moves).
// Target for every arm = the production root target (ComputeRootImprovedPolicy
// over the top-k, sigma 2 ln(WinnerVisits(400, 16)+1)); for arm 0 the
// recomputed target is checked against GumbelResult.pi_improved (pidiff). Every
// arm also logs the most-visited move and the Gumbel argmax g + logit + (50 +
// MaxN(root)) q over the top-k (q = -V(child), VMixed if unvisited). pols.f32
// per row: prior (362), then per arm (kNumArms = 14) 4 x 362: child visits, Q
// (util, NaN if unvisited), top-k mask, target.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/check.h"
#include "absl/log/initialize.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_split.h"
#include "absl/synchronization/mutex.h"
#include "cc/constants/constants.h"
#include "cc/core/probability.h"
#include "cc/data/tfrecord/record_reader.h"
#include "cc/game/board.h"
#include "cc/game/color.h"
#include "cc/game/game.h"
#include "cc/game/loc.h"
#include "cc/mcts/bias_cache.h"
#include "cc/mcts/gumbel.h"
#include "cc/mcts/node_table.h"
#include "cc/mcts/tree.h"
#include "cc/nn/engine/engine_factory.h"
#include "cc/nn/nn_interface.h"
#include "cc/proto/feature_util.h"
#include "example.pb.h"

ABSL_FLAG(std::string, model_path, "", "TRT engine.");
ABSL_FLAG(std::string, chunk_path, "", "Positions (.tfrecord.zz).");
ABSL_FLAG(std::string, out_dir, "", "Output directory.");
ABSL_FLAG(int, num_examples, 500, "First N records.");
ABSL_FLAG(int, num_threads, 64, "Worker threads (= engine batch).");
ABSL_FLAG(uint64_t, run_seed, 20261127, "Base RNG seed (= sp_pos grid).");
ABSL_FLAG(std::string, size_file, "", "Seed tree size per idx, one per line.");
ABSL_FLAG(int, salt, 0, "Per-chunk salt for the seed-tree RNG.");
ABSL_FLAG(int, budget, 400,
          "New root visits per arm (2026-12-22: was fixed at 400). Target "
          "sigma uses this budget and --k.");
ABSL_FLAG(int, k, 16,
          "Gumbel top-k for every arm except 3/4 (those use --ttts_k).");
ABSL_FLAG(
    int, pip_budget, -1,
    "New visits for arm pip (target sigma stays at --budget); -1 = --budget.");
ABSL_FLAG(int, seedpip_budget, -1,
          "New visits for arm seedpip incl. the seed round (target sigma stays "
          "at --budget); -1 = --budget.");
ABSL_FLAG(double, ttts_tau, 0.25, "TTTS (arms 3, 4) prior exponent tau.");
ABSL_FLAG(int, ttts_k, 16,
          "Candidate count for arms 3, 4 (362 = all legal moves).");
ABSL_FLAG(bool, ttts_logit_prior, false,
          "TTTS prior term = tau * logit (no uniform floor) instead of tau * "
          "log(.98 pk + .02/K).");
ABSL_FLAG(double, ttts_fpu, -1.0,
          "TTTS unvisited q = root v - fpu * sqrt(prior mass of visited "
          "candidates) (PUCT FPU form); < 0: root v.");
ABSL_FLAG(double, ttts_se_unvisited, 0.25, "TTTS se of unvisited candidates.");
ABSL_FLAG(std::string, only_arms, "",
          "Comma list of arm ids to run (sh always runs); others write zeros. "
          "Empty = all.");

namespace {

using ::game::AsLoc;
using ::game::Color;
using ::game::Game;
using ::mcts::TreeNode;
using ::tensorflow::Example;
using ::tensorflow::GetFeatureValues;
using Arr = std::array<float, constants::kMaxMovesPerPosition>;

constexpr int64_t kTimeoutUs = 400;
int KK() { return absl::GetFlag(FLAGS_k); }

struct Position {
  int idx;
  std::array<int8_t, constants::kNumBoardLocs> board;
  std::array<int16_t, constants::kNumLastMoves> last_moves;
  Color color;
  float komi;
};

uint64_t Mix(uint64_t x) {  // splitmix64
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

uint64_t SeedFor(uint64_t run_seed, int idx, int stream) {
  return Mix(Mix(run_seed ^ Mix(static_cast<uint64_t>(idx))) + stream);
}

Game MakeGame(const Position& p) {
  game::Board board(p.komi);
  for (Color c : {BLACK, WHITE}) {
    for (int i = 0; i < constants::kNumBoardLocs; ++i) {
      if (p.board[i] == c) CHECK(game::MoveOk(board.PlayMove(AsLoc(i), c)));
    }
  }
  absl::InlinedVector<game::Move, constants::kNumLastMoves> last_moves;
  for (int16_t m : p.last_moves) last_moves.push_back({p.color, AsLoc(m)});
  return Game(board, last_moves, /*init_mv_num=*/0);
}

constexpr float kSmallLogitX = -1e6f;
constexpr int kVisitX = 50;           // = gumbel.cc kVisit
constexpr float kValueScaleX = 1.0f;  // = gumbel.cc kValueScale

float VMixedX(const TreeNode* node) {  // copy of gumbel.cc VMixed
  double wq = 0, vp = 0, vn = 0;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    const float n_a = mcts::NAction(node, a);
    if (n_a > 0) {
      wq += node->move_probs[a] * mcts::Q(node, a);
      vp += node->move_probs[a];
      vn += n_a;
    }
  }
  if (vn == 0) return node->init_util_est;
  return (wq * vn / vp + node->init_util_est) / (1 + vn);
}

std::pair<int, uint64_t> Fingerprint(const TreeNode* root) {
  uint64_t h = Mix(root->n);
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a)
    h = Mix(h ^ (static_cast<uint64_t>(root->child_visits[a]) << 9 | a));
  return {root->n, h};
}

struct Seeded {
  Game game;
  std::unique_ptr<mcts::MctsNodeTable> table;
  TreeNode* root;
  int seed_n;
  uint64_t fp;
};

Seeded MakeSeeded(mcts::GumbelEvaluator& ev, const Position& p, int s,
                  uint64_t seed_seed) {
  Seeded r{MakeGame(p), std::make_unique<mcts::MctsNodeTable>(), nullptr, 0, 0};
  r.root = r.table->GetOrCreate(r.game.board().hash(), p.color, false);
  if (s > 0) {
    core::Probability sp(seed_seed);
    ev.SearchRootPuct(sp, r.game, r.table.get(), r.root, p.color, s,
                      mcts::PuctParams::Builder()
                          .set_kind(mcts::PuctRootSelectionPolicy::kLcb)
                          .build());
  }
  std::tie(r.seed_n, r.fp) = Fingerprint(r.root);
  return r;
}

int WinnerVisits(int n, int k) {  // = SearchRoot theoretical_winner_visits
  int rounds = std::max(static_cast<int>(std::log2(k)), 1), w = 0;
  for (int kt = k; kt > 1; kt /= 2)
    w += std::round(float(n) / float(rounds * kt));
  return w;
}

constexpr int kNumArms = 14;
constexpr const char* kArmNames[kNumArms] = {
    "sh",      "puct",      "seedpuct",  "seedttts", "ttts",
    "pip",     "seedpip",   "sh2pip",    "sh3pip",   "puctfull",
    "seeducb", "seedmix50", "seedmix75", "seedmix90"};
int Budget() { return absl::GetFlag(FLAGS_budget); }
constexpr int kSeedPerChild = 5;
using TopK = absl::InlinedVector<int, 16>;

float Sigma400() {
  return 2 * std::log(float(WinnerVisits(Budget(), KK()) + 1));
}  // sigma at --budget/--k (name kept)

std::vector<double> PriorK(const TreeNode* root, const TopK& topk) {
  std::vector<double> p(topk.size());
  double s = 0;
  for (size_t i = 0; i < topk.size(); ++i)
    s += (p[i] = root->move_probs[topk[i]]);
  for (auto& x : p) x = s > 0 ? x / s : 1.0 / topk.size();
  return p;
}

// = gumbel.cc ComputeRootImprovedPolicy with visited_actions = top-k (completed
// Q: top-k and visited -> Q, else v_mix).
Arr TargetTopK(const TreeNode* root, const Game& game, Color color,
               const TopK& topk, float coeff) {
  auto q_norm = [](float q) { return (q + 1.1f) / 2.2f; };
  const float v_mix = q_norm(VMixedX(root));
  Arr l;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    if (!game.IsValidMove(a, color)) {
      l[a] = -10000.0f;
      continue;
    }
    const bool in = std::find(topk.begin(), topk.end(), a) != topk.end() &&
                    mcts::NAction(root, a) > 0;
    l[a] = root->move_logits[a] + (kVisitX + coeff) * kValueScaleX *
                                      (in ? q_norm(mcts::Q(root, a)) : v_mix);
  }
  float mx = *std::max_element(l.begin(), l.end());
  double s = 0;
  Arr out;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    out[a] = std::exp(l[a] - mx);
    s += out[a];
  }
  for (auto& x : out) x /= s;
  return out;
}

int MostVisited(const TreeNode* root, const TopK& topk) {
  int best = topk[0];
  for (int a : topk)
    if (mcts::NAction(root, a) > mcts::NAction(root, best)) best = a;
  return best;
}

int GumbelArgmax(const TreeNode* root,
                 const mcts::GumbelEvaluator::AllocResult& r) {
  const float vmix = VMixedX(root);
  int best = -1;
  float bs = -1e30f;
  for (size_t i = 0; i < r.topk.size(); ++i) {
    const int a = r.topk[i];
    const float q = mcts::NAction(root, a) > 0 ? mcts::Q(root, a) : vmix;
    const float s = r.gumbel[i] + r.logit[i] +
                    (kVisitX + mcts::MaxN(root)) * kValueScaleX * q;
    if (s > bs) {
      bs = s;
      best = a;
    }
  }
  return best;
}

int PuctSelect(const TreeNode* root, const TopK& topk) {
  const auto pk = PriorK(root, topk);
  double ntot = 0;
  for (int a : topk) ntot += mcts::NAction(root, a);
  const double c = 1.0 + 0.45 * std::log((ntot + 500.0) / 500.0),
               canon = 1.0 + ntot;
  int best = topk[0];
  double bs = -1e30;
  for (size_t i = 0; i < topk.size(); ++i) {
    const int a = topk[i];
    const double na = mcts::NAction(root, a);
    const double q = na > 0 ? mcts::Q(root, a) : root->v;  // FPU reduction 0
    const double s = q + c * pk[i] * std::sqrt(canon) / (1.0 + na);
    if (s > bs) {
      bs = s;
      best = a;
    }
  }
  return best;
}

int UcbSelect(const TreeNode* root, const TopK& topk) {
  double ntot = 0;
  for (int a : topk) ntot += mcts::NAction(root, a);
  const double lt = std::log(std::max(ntot, 1.0));
  int best = topk[0];
  double bs = -1e30;
  for (int a : topk) {
    const double na = mcts::NAction(root, a);
    if (na == 0) return a;
    const double s = (mcts::Q(root, a) + 1.1) / 2.2 + std::sqrt(2.0 * lt / na);
    if (s > bs) {
      bs = s;
      best = a;
    }
  }
  return best;
}

double SettleSe(double n) {  // 1.48 x treesnap median |mean_s - mean_final|,
                             // log-log interpolation
  static const double xs[4] = {8, 32, 128, 512},
                      ys[4] = {.074, .058, .044, .028};
  const double lx = std::log(std::max(n, 1.0));
  int i = 0;
  while (i < 2 && lx > std::log(xs[i + 1])) ++i;
  const double sl = (std::log(ys[i + 1]) - std::log(ys[i])) /
                    (std::log(xs[i + 1]) - std::log(xs[i]));
  return 1.48 * std::exp(std::log(ys[i]) + sl * (lx - std::log(xs[i])));
}

std::vector<double> PBest(const TreeNode* root, const TopK& topk) {
  const double kTau = absl::GetFlag(FLAGS_ttts_tau);
  const bool logit_prior = absl::GetFlag(FLAGS_ttts_logit_prior);
  if (logit_prior &&
      topk.size() >
          16) {  // once: log p - logit should be constant over the candidates
    static std::once_flag once;
    std::call_once(once, [&] {
      double lo = 1e300, hi = -1e300;
      for (int a : topk)
        if (root->move_probs[a] > 0) {
          const double d =
              std::log(double(root->move_probs[a])) - root->move_logits[a];
          lo = std::min(lo, d);
          hi = std::max(hi, d);
        }
      LOG(WARNING) << "logit check: K " << topk.size()
                   << " log p - logit range " << hi - lo;
    });
  }
  const size_t K = topk.size();
  const auto pk = PriorK(root, topk);
  std::vector<double> q(K), se(K), lw(K);
  const double fpu = absl::GetFlag(FLAGS_ttts_fpu),
               se_u = absl::GetFlag(FLAGS_ttts_se_unvisited);
  double p_explored = 0;
  for (size_t i = 0; i < K; ++i)
    if (mcts::NAction(root, topk[i]) > 0)
      p_explored += root->move_probs[topk[i]];
  const double q_u = fpu < 0 ? root->v : root->v - fpu * std::sqrt(p_explored);
  for (size_t i = 0; i < K; ++i) {
    const double na = mcts::NAction(root, topk[i]);
    q[i] = na > 0 ? mcts::Q(root, topk[i]) : q_u;
    se[i] = na > 0 ? SettleSe(na) : se_u;
  }
  double mx = -1e300;
  for (size_t i = 0; i < K; ++i) {
    double ev = 0;
    for (size_t j = 0; j < K; ++j)
      if (q[j] > q[i])
        ev += (q[j] - q[i]) * (q[j] - q[i]) /
              (2 * (se[i] * se[i] + se[j] * se[j]));
    lw[i] = (logit_prior ? kTau * root->move_logits[topk[i]]
                         : kTau * std::log(0.98 * pk[i] + 0.02 / K)) -
            ev;
    mx = std::max(mx, lw[i]);
  }
  double s = 0;
  for (auto& x : lw) s += (x = std::exp(x - mx));
  for (auto& x : lw) x /= s;
  return lw;
}

int Draw(const std::vector<double>& w, std::mt19937_64& rng, int exclude) {
  double s = 0;
  for (size_t i = 0; i < w.size(); ++i)
    if (int(i) != exclude) s += w[i];
  if (!(s > 0)) {  // all mass on the excluded move: largest remaining weight
    int b = exclude == 0 ? 1 : 0;
    for (size_t i = 0; i < w.size(); ++i)
      if (int(i) != exclude && w[i] > w[b]) b = i;
    return b;
  }
  double u = std::uniform_real_distribution<double>(0, s)(rng), m = 0;
  int last = -1;
  for (size_t i = 0; i < w.size(); ++i) {
    if (int(i) == exclude) continue;
    last = i;
    m += w[i];
    if (u < m) return i;
  }
  return last;
}

int TttsSelect(const TreeNode* root, const TopK& topk, std::mt19937_64& rng) {
  if (topk.size() == 1) return topk[0];
  const auto P = PBest(root, topk);
  const int lead = Draw(P, rng, -1);
  if (std::uniform_real_distribution<double>(0, 1)(rng) < 0.5)
    return topk[lead];
  return topk[Draw(P, rng, lead)];
}

int PipSelect(const TreeNode* root, const TopK& topk) {
  auto q_norm = [](double q) { return (q + 1.1) / 2.2; };
  const size_t K = topk.size();
  const auto pk = PriorK(root, topk);
  const double vmix = VMixedX(root), coeff = kVisitX + Sigma400();
  std::vector<double> z(K);
  double mx = -1e300;
  for (size_t i = 0; i < K; ++i) {
    const int a = topk[i];
    z[i] = root->move_logits[a] +
           coeff * q_norm(mcts::NAction(root, a) > 0 ? mcts::Q(root, a) : vmix);
    mx = std::max(mx, z[i]);
  }
  double s = 0;
  for (auto& x : z) s += (x = std::exp(x - mx));
  int best = topk[0];
  double bg = -1;
  for (size_t i = 0; i < K; ++i) {
    const double pw = 0.75 * z[i] / s + 0.25 * pk[i],
                 n = mcts::NAction(root, topk[i]) + 1.0;
    const double g =
        pw * (1 - pw) * (std::pow(n, -0.6) - std::pow(n + 1, -0.6));
    if (g > bg) {
      bg = g;
      best = topk[i];
    }
  }
  return best;
}

bool ArmOn(int arm) {
  const std::string f = absl::GetFlag(FLAGS_only_arms);
  if (f.empty()) return true;
  for (absl::string_view x : absl::StrSplit(f, ','))
    if (x == std::to_string(arm)) return true;
  return false;
}

int MixSelect(const TreeNode* root, const TopK& topk, double w) {
  auto q_norm = [](double q) { return (q + 1.1) / 2.2; };
  const size_t K = topk.size();
  const auto P = PBest(root, topk);
  const auto pk = PriorK(root, topk);
  const double vmix = VMixedX(root), coeff = kVisitX + Sigma400();
  std::vector<double> z(K), sh(K);
  double mx = -1e300;
  for (size_t i = 0; i < K; ++i) {
    const int a = topk[i];
    z[i] = root->move_logits[a] +
           coeff * q_norm(mcts::NAction(root, a) > 0 ? mcts::Q(root, a) : vmix);
    mx = std::max(mx, z[i]);
  }
  double zs = 0, ss = 0, ntot = 0;
  for (auto& x : z) zs += (x = std::exp(x - mx));
  for (size_t i = 0; i < K; ++i) {
    const double pw = 0.75 * z[i] / zs + 0.25 * pk[i];
    ss += (sh[i] = std::pow(pw * (1 - pw), 1.0 / 1.6));
    ntot += mcts::NAction(root, topk[i]);
  }
  int best = topk[0];
  double bd = -1e300;
  for (size_t i = 0; i < K; ++i) {
    double psi = 0.5 * P[i];
    for (size_t l = 0; l < K; ++l)
      if (l != i) psi += 0.5 * P[l] * P[i] / std::max(1.0 - P[l], 1e-12);
    const double t = w * psi + (1 - w) * sh[i] / ss;
    const double d = t * (ntot + 1) - mcts::NAction(root, topk[i]);
    if (d > bd) {
      bd = d;
      best = topk[i];
    }
  }
  return best;
}

int PickBest(const std::vector<double>& P, const TopK& topk) {
  return topk[std::max_element(P.begin(), P.end()) - P.begin()];
}

mcts::GumbelSearchParams Params(int n, int k = KK()) {  // = lcb_study Params
  return mcts::GumbelSearchParams::Builder()
      .set_n(n)
      .set_k(k)
      .set_noise_scaling(1.0f)
      .set_nonroot_var_scale_prior_visits(-1)
      .build();
}

void DumpArm(const TreeNode* root, const Game& game, Color color,
             const TopK& topk, std::vector<Arr>* out) {
  Arr n, q, m{};
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    n[a] = mcts::NAction(root, a);
    q[a] = n[a] > 0 && root->children[a] != nullptr
               ? mcts::Q(root, a)
               : std::numeric_limits<float>::quiet_NaN();
  }
  for (int a : topk) m[a] = 1;
  out->push_back(n);
  out->push_back(q);
  out->push_back(m);
  out->push_back(TargetTopK(root, game, color, topk, Sigma400()));
}

uint64_t TopKHash(TopK t) {  // order-independent
  std::sort(t.begin(), t.end());
  uint64_t h = 1;
  for (int a : t) h = Mix(h ^ a);
  return h;
}

void Worker(nn::NNInterface* nn, int tid, int num_threads,
            const std::vector<Position>* positions,
            const std::vector<int>* sizes, std::FILE* tsv, std::FILE* arrs,
            absl::Mutex* mu) {
  nn->RegisterThread(tid);
  const uint64_t run_seed = absl::GetFlag(FLAGS_run_seed);
  const uint64_t salted =
      run_seed ^
      Mix(0x5a17ULL + static_cast<uint64_t>(absl::GetFlag(FLAGS_salt)));
  for (size_t j = tid; j < positions->size(); j += num_threads) {
    const Position& p = (*positions)[j];
    const int sz = (*sizes)[p.idx];
    const uint64_t seed = SeedFor(run_seed, p.idx, 2);
    const uint64_t seed_seed = SeedFor(salted, p.idx, 100);
    int seed_n = -1;
    uint64_t fp = 0, tk = 0;
    bool same = true, tk_same = true;
    Arr prior{};
    std::vector<Arr> out;
    std::string line;
    for (int arm = 0; arm < kNumArms; ++arm) {
      if (arm > 0 && !ArmOn(arm)) {
        line += "\t0\t-1\t-1\t-1";
        for (int z = 0; z < 4; ++z) out.push_back(Arr{});
        continue;
      }
      mcts::BiasCache bias_cache(0.8f, 0.3f);
      mcts::GumbelEvaluator ev(nn, tid, &bias_cache);
      Seeded t = MakeSeeded(ev, p, sz, seed_seed);
      if (seed_n < 0) {
        seed_n = t.seed_n;
        fp = t.fp;
      }
      same = same && t.seed_n == seed_n && t.fp == fp;
      core::Probability prob(seed);
      TopK topk;
      int pick = -1, gpick = -1;
      uint32_t visits = 0;
      float pidiff = 0;
      if (arm == 0) {
        auto r = ev.SearchRoot(prob, t.game, t.table.get(), t.root, p.color,
                               Params(Budget()));
        for (const auto& cs : r.child_stats) topk.push_back(cs.move);
        pick = r.mcts_move;
        visits = r.visits;
        const Arr mine = TargetTopK(t.root, t.game, p.color, topk, Sigma400());
        for (int a = 0; a < constants::kMaxMovesPerPosition; ++a)
          pidiff = std::max(pidiff, std::abs(mine[a] - r.pi_improved[a]));
        mcts::GumbelEvaluator::AllocResult ar;  // for the Gumbel argmax log
        for (const auto& cs : r.child_stats) {
          ar.topk.push_back(cs.move);
          ar.gumbel.push_back(cs.gumbel_noise);
          ar.logit.push_back(cs.logit);
        }
        gpick = GumbelArgmax(t.root, ar);
      } else if (arm == 9) {  // puctfull: SearchRootPuct over all legal moves
                              // (match opponent)
        auto r = ev.SearchRootPuct(
            prob, t.game, t.table.get(), t.root, p.color, Budget(),
            mcts::PuctParams::Builder()
                .set_kind(mcts::PuctRootSelectionPolicy::kLcb)
                .set_root_fpu(0.1f)
                .set_lcb_min_visit_frac(0.1f)
                .build());
        for (int a = 0; a < constants::kMaxMovesPerPosition; ++a)
          if (t.game.IsValidMove(a, p.color)) topk.push_back(a);
        pick = r.mcts_move;
        visits =
            Budget();  // SearchRootPuct runs exactly n playouts from the root
        mcts::GumbelEvaluator::AllocResult ar;
        for (int a : topk) {
          ar.topk.push_back(a);
          ar.gumbel.push_back(0);
          ar.logit.push_back(t.root->move_logits[a]);
        }
        gpick = GumbelArgmax(t.root, ar);
      } else {
        std::mt19937_64 rng(SeedFor(run_seed, p.idx, 7));
        const bool seeded = arm == 2 || arm == 3 || arm == 6 || arm >= 10;
        int seed_visits = 0;
        const int sh_rounds = arm == 7 ? 2 : arm == 8 ? 3 : 0;
        std::vector<int> surv;  // positions in ar.topk, current round order
        int round = 0, pos = 0;
        auto fn = [&](TreeNode* root,
                      const mcts::GumbelEvaluator::AllocResult& ar,
                      int step) -> int {
          const TopK& tk = ar.topk;
          if (round < sh_rounds) {
            const int K = static_cast<int>(tk.size());
            if (surv.empty())
              for (int i = 0; i < K; ++i) surv.push_back(i);
            int kr = static_cast<int>(surv.size());
            const int v = static_cast<int>(std::round(
                float(Budget()) / float(4 * kr)));  // num_rounds = log2(16) = 4
            if (pos == v * kr) {  // end of round: keep top half by the
                                  // SearchRoot sort key
              const float sig = kVisitX + mcts::MaxN(root);
              auto key = [&](int i) {
                return ar.gumbel[i] + ar.logit[i] +
                       sig * kValueScaleX * mcts::Q(root, tk[i]);
              };
              std::sort(surv.begin(), surv.end(),
                        [&](int x, int y) { return key(x) > key(y); });
              surv.resize(kr / 2);
              kr /= 2;
              ++round;
              pos = 0;
            }
            if (round < sh_rounds) return tk[surv[pos++ % kr]];
          }
          if (seeded && step < kSeedPerChild * static_cast<int>(tk.size())) {
            ++seed_visits;
            return tk[step % tk.size()];
          }
          if (arm == 1 || arm == 2) return PuctSelect(root, tk);
          if (arm == 10) return UcbSelect(root, tk);
          if (arm >= 11)
            return MixSelect(root, tk,
                             arm == 11   ? 0.5
                             : arm == 12 ? 0.75
                                         : 0.9);
          if (arm == 3 || arm == 4) return TttsSelect(root, tk, rng);
          return PipSelect(root, tk);
        };
        auto r = ev.SearchRootAlloc(
            prob, t.game, t.table.get(), t.root, p.color,
            Params(arm == 5 && absl::GetFlag(FLAGS_pip_budget) > 0
                       ? absl::GetFlag(FLAGS_pip_budget)
                   : arm == 6 && absl::GetFlag(FLAGS_seedpip_budget) > 0
                       ? absl::GetFlag(FLAGS_seedpip_budget)
                       : Budget(),
                   arm == 3 || arm == 4 ? absl::GetFlag(FLAGS_ttts_k) : KK()),
            fn);
        topk = r.topk;
        visits = r.visits;
        gpick = GumbelArgmax(t.root, r);
        if (arm == 1 || arm == 2 || arm == 10)
          pick = MostVisited(t.root, topk);
        else if (arm == 3 || arm == 4)
          pick = PickBest(PBest(t.root, topk), topk);
        else
          pick = gpick;
      }
      if (arm == 0) tk = TopKHash(topk);
      tk_same = tk_same && TopKHash(topk) == tk;
      line += absl::StrFormat("\t%d\t%d\t%d\t%d", visits, pick, gpick,
                              MostVisited(t.root, topk));
      if (arm == 0) line += absl::StrFormat("\t%.3g", pidiff);
      DumpArm(t.root, t.game, p.color, topk, &out);
      prior = t.root->move_probs;
    }
    absl::MutexLock l(mu);
    std::fprintf(tsv, "%d\t%d\t%d\t%d\t%d%s\n", p.idx, sz, seed_n,
                 static_cast<int>(same), static_cast<int>(tk_same),
                 line.c_str());
    std::fflush(tsv);
    std::fwrite(prior.data(), sizeof(float), prior.size(), arrs);
    for (auto& o : out) std::fwrite(o.data(), sizeof(float), o.size(), arrs);
    std::fflush(arrs);
  }
  nn->UnregisterThread(tid);
}

}  // namespace

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::InitializeLog();
  const std::string out_dir = absl::GetFlag(FLAGS_out_dir);
  const int num_threads = absl::GetFlag(FLAGS_num_threads);
  CHECK(!out_dir.empty());

  std::vector<Position> positions;
  data::SequentialRecordReader reader(absl::GetFlag(FLAGS_chunk_path),
                                      data::RecordReaderOptions::Zlib());
  CHECK(reader.Init().ok());
  std::string record;
  for (int idx = 0; idx < absl::GetFlag(FLAGS_num_examples); ++idx) {
    CHECK(reader.ReadRecord(&record).ok()) << "chunk ended at record " << idx;
    Example ex;
    CHECK(ex.ParseFromString(record));
    Position p;
    p.idx = idx;
    const std::string& b = GetFeatureValues<std::string>("board", ex).Get(0);
    const std::string& lm =
        GetFeatureValues<std::string>("last_moves", ex).Get(0);
    const std::string& c = GetFeatureValues<std::string>("color", ex).Get(0);
    CHECK_EQ(b.size(), sizeof(p.board));
    CHECK_EQ(lm.size(), sizeof(p.last_moves));
    std::memcpy(p.board.data(), b.data(), b.size());
    std::memcpy(p.last_moves.data(), lm.data(), lm.size());
    std::memcpy(&p.color, c.data(), sizeof(Color));
    p.komi = GetFeatureValues<float>("komi", ex).Get(0);
    positions.push_back(p);
  }

  const std::string model_path = absl::GetFlag(FLAGS_model_path);
  nn::NNInterface nn_interface(
      num_threads, kTimeoutUs, /*cache_size=*/0,
      nn::CreateEngine(nn::KindFromEnginePath(model_path), model_path,
                       num_threads, nn::GetVersionFromModelPath(model_path)));
  std::FILE* tsv = std::fopen((out_dir + "/rows.tsv").c_str(), "w");
  std::FILE* arrs = std::fopen((out_dir + "/pols.f32").c_str(), "wb");
  CHECK(tsv && arrs);
  std::string header = "idx\tsize\tseed_n\tseed_same\ttopk_same";
  for (int i = 0; i < kNumArms; ++i) {
    const char* sn = kArmNames[i];
    header += absl::StrFormat("\tvis_%s\tpick_%s\tgpick_%s\tmpick_%s", sn, sn,
                              sn, sn);
    if (i == 0) header += "\tpidiff";
  }
  std::fprintf(tsv, "%s\n", header.c_str());
  std::vector<int> sizes;
  {
    std::ifstream f(absl::GetFlag(FLAGS_size_file));
    for (int x; f >> x;) sizes.push_back(x);
    CHECK(!sizes.empty());
  }
  absl::Mutex mu;
  std::vector<std::thread> threads;
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back(Worker, &nn_interface, t, num_threads, &positions,
                         &sizes, tsv, arrs, &mu);
  }
  for (auto& t : threads) t.join();
  std::fclose(tsv);
  std::fclose(arrs);
  return 0;
}
