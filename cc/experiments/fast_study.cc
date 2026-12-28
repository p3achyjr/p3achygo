// 2026-12-02 (user) fast-search budget study. Per position: PUCT seed tree as
// reuse_grid_study (kLcb; size drawn from
// --size_file with SeedFor(salted, idx, 50); seed RNG SeedFor(salted, idx,
// 100)). For each search setting s in {Gumbel k4, k5, k6, k7 (noise 1.0, tau
// 0), PUCT (kVisitCountSample params of self-play fast search, root fpu 0.05,
// tau 0)}, each arm on its own rebuilt seed tree with its own BiasCache +
// evaluator, search RNG SeedFor(run_seed, idx, 10 + s) for every arm:
//   f60, f80, f100: flat search.
//   b40: search 40 [signals], then continue the same tree with 80 more (=
//   c120). vfs: n_v = n_pre >= 208 ? 0 : round(104 - n_pre / 2); n_v == 0 ->
//   improved policy of the seed tree (no search). vb / vc: base round(n_v / 2)
//   [signals], then continue to round(1.5 n_v) total.
// Target per arm = GumbelResult.pi_improved of the last call (PUCT: root visit
// distribution), move = mcts_move (tau 0).
// --div_seeds R > 0: also f80 with R extra search RNGs SeedFor(run_seed, idx,
// 1000 + 10 s + r) -> div.f32 / div.tsv. pols.f32 per row 41 x 362: prior, then
// per setting [f60, f80, f100, b40, c120, vfs, vb, vc].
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
ABSL_FLAG(uint64_t, run_seed, 20261202, "Base RNG seed.");
ABSL_FLAG(std::string, size_file, "",
          "Seed tree sizes to draw from, one per line.");
ABSL_FLAG(int, salt, 0, "Per-chunk salt for the size draw and seed-tree RNG.");
ABSL_FLAG(int, div_seeds, 0,
          "Extra f80 search seeds per setting for the diversity measurement.");

namespace {

using ::game::AsLoc;
using ::game::Color;
using ::game::Game;
using ::mcts::TreeNode;
using ::tensorflow::Example;
using ::tensorflow::GetFeatureValues;
using Arr = std::array<float, constants::kMaxMovesPerPosition>;

constexpr int64_t kTimeoutUs = 400;
constexpr int kNumSettings = 5;
constexpr int kSettingK[kNumSettings] = {4, 5, 6, 7, 0};  // 0 = PUCT
constexpr const char* kSettingName[kNumSettings] = {"g4", "g5", "g6", "g7",
                                                    "puct"};
constexpr const char* kArm[8] = {"f60",  "f80", "f100", "b40",
                                 "c120", "vfs", "vb",   "vc"};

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

struct Res {
  Arr pi;
  int move, spent;
};

// One search call of `n` new visits under setting `s` on `t`. n == 0 ->
// improved policy of the current tree.
Res Run(mcts::GumbelEvaluator& ev, core::Probability& prob, Seeded& t,
        Color color, int s, int n) {
  if (n <= 0) {
    Arr pi =
        ImprovedUnion(t.root, t.game, color,
                      2 * std::log(static_cast<float>(mcts::MaxN(t.root) + 1)));
    return {
        pi,
        static_cast<int>(std::max_element(pi.begin(), pi.end()) - pi.begin()),
        0};
  }
  if (kSettingK[s] == 0) {
    auto r = ev.SearchRootPuct(
        prob, t.game, t.table.get(), t.root, color, n,
        mcts::PuctParams::Builder()
            .set_kind(mcts::PuctRootSelectionPolicy::kVisitCountSample)
            .set_c_puct(1.05f)
            .set_c_puct_visit_scaling(0.28f)
            .set_c_puct_v_2(0.0f)
            .set_tau(0.0f)
            .set_root_fpu(0.05f)
            .build());
    return {r.pi_improved, r.mcts_move, n};
  }
  auto r = ev.SearchRoot(prob, t.game, t.table.get(), t.root, color,
                         mcts::GumbelSearchParams::Builder()
                             .set_n(n)
                             .set_k(kSettingK[s])
                             .set_noise_scaling(1.0f)
                             .set_tau(0.0f)
                             .set_nonroot_var_scale_prior_visits(-1)
                             .build());
  return {r.pi_improved, r.mcts_move, r.visits};
}

void Worker(nn::NNInterface* nn, int tid, int num_threads,
            const std::vector<Position>* positions,
            const std::vector<int>* sizes, std::FILE* tsv, std::FILE* arrs,
            std::FILE* dtsv, std::FILE* darrs, absl::Mutex* mu) {
  nn->RegisterThread(tid);
  const uint64_t run_seed = absl::GetFlag(FLAGS_run_seed);
  const uint64_t salted =
      run_seed ^
      Mix(0x5a17ULL + static_cast<uint64_t>(absl::GetFlag(FLAGS_salt)));
  const int div_seeds = absl::GetFlag(FLAGS_div_seeds);
  for (size_t j = tid; j < positions->size(); j += num_threads) {
    const Position& p = (*positions)[j];
    const int sz = (*sizes)[SeedFor(salted, p.idx, 50) % sizes->size()];
    const uint64_t seed_seed = SeedFor(salted, p.idx, 100);
    int seed_n = -1;
    uint64_t fp = 0;
    bool same = true;
    Arr prior{};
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
    std::vector<Arr> out;
    std::string line, dline;
    std::vector<Arr> dout;
    int n_pre = -1;
    for (int s = 0; s < kNumSettings; ++s) {
      const uint64_t seed = SeedFor(run_seed, p.idx, 10 + s);
      Res r[8];
      Sig sig_b40, sig_vb;
      int n_v = 0, nb = 0, nt = 0;
      for (int a = 0; a < 3; ++a) {
        arm([&](mcts::GumbelEvaluator& ev, Seeded& t) {
          if (n_pre < 0) n_pre = t.root->n;
          core::Probability prob(seed);
          r[a] = Run(ev, prob, t, p.color, s, 60 + 20 * a);
        });
      }
      arm([&](mcts::GumbelEvaluator& ev, Seeded& t) {
        core::Probability prob(seed);
        r[3] = Run(ev, prob, t, p.color, s, 40);
        sig_b40 = Signals(t.root);
        r[4] = Run(ev, prob, t, p.color, s, 80);
      });
      n_v = n_pre >= 208 ? 0 : static_cast<int>(std::lround(104 - n_pre / 2.0));
      nb = static_cast<int>(std::lround(n_v / 2.0));
      nt = static_cast<int>(std::lround(1.5 * n_v));
      arm([&](mcts::GumbelEvaluator& ev, Seeded& t) {
        core::Probability prob(seed);
        r[5] = Run(ev, prob, t, p.color, s, n_v);
      });
      arm([&](mcts::GumbelEvaluator& ev, Seeded& t) {
        core::Probability prob(seed);
        r[6] = Run(ev, prob, t, p.color, s, nb);
        sig_vb = Signals(t.root);
        r[7] = Run(ev, prob, t, p.color, s, nt - nb);
      });
      line += absl::StrFormat("\t%d\t%d\t%d", n_v, nb, nt);
      for (int a = 0; a < 8; ++a)
        line += absl::StrFormat("\t%d\t%d", r[a].spent, r[a].move);
      line += SigStr(sig_b40) + SigStr(sig_vb);
      for (int a = 0; a < 8; ++a) out.push_back(r[a].pi);
      for (int d = 0; d < div_seeds; ++d) {
        arm([&](mcts::GumbelEvaluator& ev, Seeded& t) {
          core::Probability prob(SeedFor(run_seed, p.idx, 1000 + 10 * s + d));
          Res x = Run(ev, prob, t, p.color, s, 80);
          dout.push_back(x.pi);
          dline += absl::StrFormat("\t%d", x.move);
        });
      }
    }
    absl::MutexLock l(mu);
    std::fprintf(tsv, "%d\t%d\t%d\t%d\t%d%s\n", p.idx, sz, seed_n,
                 static_cast<int>(same), n_pre, line.c_str());
    std::fflush(tsv);
    std::fwrite(prior.data(), sizeof(float), prior.size(), arrs);
    for (auto& o : out) std::fwrite(o.data(), sizeof(float), o.size(), arrs);
    std::fflush(arrs);
    if (div_seeds > 0) {
      std::fprintf(dtsv, "%d%s\n", p.idx, dline.c_str());
      std::fflush(dtsv);
      for (auto& o : dout)
        std::fwrite(o.data(), sizeof(float), o.size(), darrs);
      std::fflush(darrs);
    }
  }
  nn->UnregisterThread(tid);
}

}  // namespace

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::InitializeLog();
  const std::string out_dir = absl::GetFlag(FLAGS_out_dir);
  const int num_threads = absl::GetFlag(FLAGS_num_threads);
  const int div_seeds = absl::GetFlag(FLAGS_div_seeds);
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
  std::FILE* dtsv =
      div_seeds > 0 ? std::fopen((out_dir + "/div.tsv").c_str(), "w") : nullptr;
  std::FILE* darrs = div_seeds > 0
                         ? std::fopen((out_dir + "/div.f32").c_str(), "wb")
                         : nullptr;
  CHECK(tsv && arrs);
  if (div_seeds > 0) CHECK(dtsv && darrs);
  std::string header = "idx\tsize\tseed_n\tseed_same\tn_pre";
  for (int s = 0; s < kNumSettings; ++s) {
    const std::string sn = kSettingName[s];
    header += "\tnv_" + sn + "\tnb_" + sn + "\tnt_" + sn;
    for (int a = 0; a < 8; ++a)
      header +=
          absl::StrFormat("\tvis_%s_%s\tmove_%s_%s", kArm[a], sn, kArm[a], sn);
    for (const char* tag : {"b40", "vb"})
      for (const char* f : kSigNames)
        header += absl::StrFormat("\t%s_%s_%s", f, tag, sn);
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
                         &sizes, tsv, arrs, dtsv, darrs, &mu);
  }
  for (auto& t : threads) t.join();
  std::fclose(tsv);
  std::fclose(arrs);
  if (dtsv) std::fclose(dtsv);
  if (darrs) std::fclose(darrs);
  return 0;
}
