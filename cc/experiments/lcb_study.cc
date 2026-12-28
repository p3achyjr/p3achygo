// 2026-12-03 (user) LCB-target study, step 1 (target only). Per position: PUCT
// seed tree exactly as reuse_grid_study (default PuctParams kLcb, size = the
// position's real n_pre via --size_by_idx file, seed RNG SeedFor(salted, idx,
// 100)), Gumbel RNG SeedFor(run_seed, idx, 2). Arms, each on its own rebuilt
// seed tree with its own BiasCache + evaluator:
//   S400: Gumbel(400, 16) from the seed tree.
//   S200: Gumbel(200, 16) from the seed tree [signals], then C600: continue the
//   same tree with Gumbel(400, 16) (600 total).
// Per search a block of 7 x 362 f32: NAction, Q (util; NaN if unvisited),
// child->n, raw child->v_var, masked logit (illegal = -1e6), in-target mask
// (S400/S200: the call's top-k; C600: every visited child), and the target pi.
// S400/S200 pi = GumbelResult.pi_improved (sigma 2 ln(WinnerVisits(n,16)+1));
// C600 pi = ImprovedUnion over all visited children with sigma 2
// ln(WinnerVisits(600,16)+1) (= reuse_grid_study continuation). rows.tsv holds
// v_mix (raw Q units) and sigma per search so the target can be recomputed
// offline with Q replaced by an LCB. pols.f32 per row: prior (362), then S400,
// S200, C600 blocks (7 x 362 each).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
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

namespace {

using ::game::AsLoc;
using ::game::Color;
using ::game::Game;
using ::mcts::TreeNode;
using ::tensorflow::Example;
using ::tensorflow::GetFeatureValues;
using Arr = std::array<float, constants::kMaxMovesPerPosition>;

constexpr int64_t kTimeoutUs = 400;
constexpr int kK = 16;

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

struct Sig {
  float root_err, root_nn_q, root_q, root_var, c1_q, c2_q, c1_var, c2_var,
      c1_err, c2_err, lcb1_minus_ucb2;
  int c1_n, c2_n;
};

Sig Signals(TreeNode* root) {  // = reuse_grid_study Signals
  Sig o;
  Arr n, q;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    n[a] = mcts::NAction(root, a);
    q[a] = n[a] > 0 ? mcts::QOutcome(root, a)
                    : std::numeric_limits<float>::quiet_NaN();
  }
  o.root_err = root->init_err_est;
  o.root_nn_q = root->init_outcome_est;
  o.root_q = mcts::VOutcome(root);
  o.root_var = root->v_outcome_var;
  int a1 = -1, a2 = -1;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    if (n[a] <= 0) continue;
    if (a1 < 0 || n[a] > n[a1]) {
      a2 = a1;
      a1 = a;
    } else if (a2 < 0 || n[a] > n[a2]) {
      a2 = a;
    }
  }
  auto cvar = [&](int a) {
    const TreeNode* c = root->children[a];
    return c == nullptr ? 0.0f : static_cast<float>(c->v_outcome_var);
  };
  auto cerr = [&](int a) {
    const TreeNode* c = root->children[a];
    return c == nullptr ? 0.0f : c->init_err_est;
  };
  o.c1_n = a1 < 0 ? 0 : n[a1];
  o.c2_n = a2 < 0 ? 0 : n[a2];
  o.c1_q = a1 < 0 ? 0 : q[a1];
  o.c2_q = a2 < 0 ? 0 : q[a2];
  o.c1_var = a1 < 0 ? 0 : cvar(a1);
  o.c2_var = a2 < 0 ? 0 : cvar(a2);
  o.c1_err = a1 < 0 ? 0 : cerr(a1);
  o.c2_err = a2 < 0 ? 0 : cerr(a2);
  o.lcb1_minus_ucb2 = (a1 < 0 || a2 < 0) ? 0
                                         : mcts::Lcb(root, a1, 0.05f) -
                                               mcts::Ucb(root, a2, 0.05f);
  return o;
}

std::string SigStr(const Sig& s) {
  return absl::StrFormat(
      "\t%.6f\t%.6f\t%.6f\t%.6f\t%d\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%."
      "6f",
      s.root_err, s.root_nn_q, s.root_q, s.root_var, s.c1_n, s.c2_n, s.c1_q,
      s.c2_q, s.c1_var, s.c2_var, s.c1_err, s.c2_err, s.lcb1_minus_ucb2);
}
constexpr const char* kSigNames[13] = {
    "root_err", "root_nn_q", "root_q",         "root_var", "c1_n",
    "c2_n",     "c1_q",      "c2_q",           "c1_var",   "c2_var",
    "c1_err",   "c2_err",    "lcb1_minus_ucb2"};

int WinnerVisits(int n, int k) {  // = SearchRoot theoretical_winner_visits
  int rounds = std::max(static_cast<int>(std::log2(k)), 1), w = 0;
  for (int kt = k; kt > 1; kt /= 2)
    w += std::round(float(n) / float(rounds * kt));
  return w;
}

Arr ImprovedUnion(TreeNode* root, const Game& game, Color color,
                  float max_n) {  // = reuse_grid_study
  auto q_norm = [](float q) { return (q + 1.1f) / 2.2f; };
  const float v_mix = q_norm(VMixedX(root));
  Arr logits;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    if (!game.IsValidMove(a, color)) {
      logits[a] = kSmallLogitX;
      continue;
    }
    const float q =
        mcts::NAction(root, a) > 0 ? q_norm(mcts::Q(root, a)) : v_mix;
    logits[a] = root->move_logits[a] + (kVisitX + max_n) * kValueScaleX * q;
  }
  float mx = *std::max_element(logits.begin(), logits.end());
  double s = 0;
  Arr out;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    out[a] = std::exp(logits[a] - mx);
    s += out[a];
  }
  for (auto& x : out) x /= s;
  return out;
}

mcts::GumbelSearchParams Params(int n) {  // = reuse_grid_study Params(n, 16)
  return mcts::GumbelSearchParams::Builder()
      .set_n(n)
      .set_k(kK)
      .set_noise_scaling(1.0f)
      .set_nonroot_var_scale_prior_visits(-1)
      .build();
}

// 7 x 362 block + scalars "v_mix sigma".
std::string Dump(TreeNode* root, const Game& game, Color color,
                 const Arr& in_target, const Arr& pi, float sigma,
                 std::vector<Arr>* out) {
  Arr n, q, cn, cv, lg;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    n[a] = mcts::NAction(root, a);
    const TreeNode* c = root->children[a];
    q[a] = n[a] > 0 && c != nullptr ? mcts::Q(root, a)
                                    : std::numeric_limits<float>::quiet_NaN();
    cn[a] = c == nullptr ? 0 : c->n;
    cv[a] = c == nullptr ? 0.0f : static_cast<float>(c->v_var);
    lg[a] = game.IsValidMove(a, color) ? root->move_logits[a] : kSmallLogitX;
  }
  for (const Arr& x : {n, q, cn, cv, lg, in_target, pi}) out->push_back(x);
  return absl::StrFormat("\t%.7f\t%.7f", VMixedX(root), sigma);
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
    uint64_t fp = 0;
    bool same = true;
    Arr prior{};
    std::vector<Arr> out;
    std::string line;
    auto topk_mask = [](const mcts::GumbelResult& r) {
      Arr m{};
      for (const auto& cs : r.child_stats) m[cs.move] = 1;
      return m;
    };
    auto arm = [&](auto&& fn) {
      mcts::BiasCache bias_cache(0.8f, 0.3f);
      mcts::GumbelEvaluator ev(nn, tid, &bias_cache);
      Seeded t = MakeSeeded(ev, p, sz, seed_seed);
      if (seed_n < 0) {
        seed_n = t.seed_n;
        fp = t.fp;
      }
      same = same && t.seed_n == seed_n && t.fp == fp;
      fn(ev, t);
      prior = t.root->move_probs;
    };
    Sig sig;
    arm([&](mcts::GumbelEvaluator& ev, Seeded& t) {
      core::Probability prob(seed);
      auto r = ev.SearchRoot(prob, t.game, t.table.get(), t.root, p.color,
                             Params(400));
      line += absl::StrFormat("\t%d", r.visits);
      line += Dump(t.root, t.game, p.color, topk_mask(r), r.pi_improved,
                   2 * std::log(float(WinnerVisits(400, kK) + 1)), &out);
    });
    arm([&](mcts::GumbelEvaluator& ev, Seeded& t) {
      core::Probability prob(seed);
      auto r = ev.SearchRoot(prob, t.game, t.table.get(), t.root, p.color,
                             Params(200));
      line += absl::StrFormat("\t%d", r.visits);
      line += Dump(t.root, t.game, p.color, topk_mask(r), r.pi_improved,
                   2 * std::log(float(WinnerVisits(200, kK) + 1)), &out);
      sig = Signals(t.root);
      auto r2 = ev.SearchRoot(prob, t.game, t.table.get(), t.root, p.color,
                              Params(400));
      Arr vis{};
      for (int a = 0; a < constants::kMaxMovesPerPosition; ++a)
        vis[a] = mcts::NAction(t.root, a) > 0 ? 1 : 0;
      const float sg = 2 * std::log(float(WinnerVisits(600, kK) + 1));
      line += absl::StrFormat("\t%d", r2.visits);
      line += Dump(t.root, t.game, p.color, vis,
                   ImprovedUnion(t.root, t.game, p.color, sg), sg, &out);
    });
    line += SigStr(sig);
    absl::MutexLock l(mu);
    std::fprintf(tsv, "%d\t%d\t%d\t%d%s\n", p.idx, sz, seed_n,
                 static_cast<int>(same), line.c_str());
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
  std::string header = "idx\tsize\tseed_n\tseed_same";
  for (const char* sn : {"s400", "s200", "c600"})
    header += absl::StrFormat("\tvis_%s\tvmix_%s\tsigma_%s", sn, sn, sn);
  for (const char* f : kSigNames) header += absl::StrFormat("\t%s_200", f);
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
