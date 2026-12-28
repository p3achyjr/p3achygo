// 2026-11-27 (user Q1/Q2) visit-grid study on reused trees. Per position: PUCT
// seed tree exactly as reuse_full_study (default PuctParams, fpu 0.2, kLcb;
// seed RNG keyed on (run_seed, --salt, idx)), size s = sizes[idx] with
// --size_by_idx (real n_pre of that self-play position) else drawn as in
// reuse_full_study. Then, each arm on its own rebuilt seed tree with its own
// BiasCache + evaluator, Gumbel seed SeedFor(run_seed, idx, 2) for every arm:
//   base b in {200, 300, 400, 600}: Gumbel(b, 16) [pi_b, signals_b, spent_b],
//   then continue on the same tree to totals 800, 1200, 1600 (SearchRoot(T -
//   prev, 16), same RNG) [ImprovedUnion with visit advantage 2
//   ln(WinnerVisits(T,16)+1)]. fresh Gumbel(800, 16) and Gumbel(1600, 16) from
//   the seed tree.
// Base 400 + continue to 800 == reuse_full_study arm X (p400, pA_fix).
// Pre-search stats of the seed tree as reuse_pre_study. pols.f32 per row 19 x
// 362 f32: prior, then per base [pi_b, c800, c1200, c1600], then fresh800,
// fresh1600.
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
#include "absl/strings/numbers.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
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
ABSL_FLAG(std::string, chunk_path, "", "Golden chunk (.tfrecord.zz).");
ABSL_FLAG(std::string, out_dir, "", "Output directory.");
ABSL_FLAG(int, num_examples, 1000, "First N records of the chunk.");
ABSL_FLAG(int, num_threads, 16, "Worker threads (= engine batch).");
ABSL_FLAG(int, arm_n, 400, "Arm visits.");
ABSL_FLAG(int, arm_k, 16, "Arm k.");
ABSL_FLAG(uint64_t, run_seed, 20261125, "Base RNG seed.");
ABSL_FLAG(std::string, size_file, "",
          "Seed tree sizes to draw from, one per line.");
ABSL_FLAG(int, salt, 0, "Per-chunk salt for the size draw and seed-tree RNG.");
ABSL_FLAG(bool, size_by_idx, false,
          "Seed size = size_file line idx (one per record) instead of a draw.");

namespace {

using ::game::AsLoc;
using ::game::Color;
using ::game::Game;
using ::mcts::TreeNode;
using ::tensorflow::Example;
using ::tensorflow::GetFeatureValues;
using Arr = std::array<float, constants::kMaxMovesPerPosition>;

constexpr int64_t kTimeoutUs = 400;
constexpr char kHeader[] =
    "idx\ts\tseed_n\tseed_same\tn_pre\tq_pre\tqz_pre\tvar_pre\tpre_kld\tnn_"
    "mcts_diff\tqz_nn\tspent200\tspentc800_200\tspentc1200_200\tspentc1600_"
    "200\troot_err_200\troot_nn_q_200\troot_q_200\troot_var_200\tc1_n_200\tc2_"
    "n_200\tc1_q_200\tc2_q_200\tc1_var_200\tc2_var_200\tc1_err_200\tc2_err_"
    "200\tlcb1_minus_ucb2_200\tspent300\tspentc800_300\tspentc1200_"
    "300\tspentc1600_300\troot_err_300\troot_nn_q_300\troot_q_300\troot_var_"
    "300\tc1_n_300\tc2_n_300\tc1_q_300\tc2_q_300\tc1_var_300\tc2_var_300\tc1_"
    "err_300\tc2_err_300\tlcb1_minus_ucb2_300\tspent400\tspentc800_"
    "400\tspentc1200_400\tspentc1600_400\troot_err_400\troot_nn_q_400\troot_q_"
    "400\troot_var_400\tc1_n_400\tc2_n_400\tc1_q_400\tc2_q_400\tc1_var_400\tc2_"
    "var_400\tc1_err_400\tc2_err_400\tlcb1_minus_ucb2_400\tspent600\tspentc800_"
    "600\tspentc1200_600\tspentc1600_600\troot_err_600\troot_nn_q_600\troot_q_"
    "600\troot_var_600\tc1_n_600\tc2_n_600\tc1_q_600\tc2_q_600\tc1_var_600\tc2_"
    "var_600\tc1_err_600\tc2_err_600\tlcb1_minus_ucb2_"
    "600\tspentf800\tspentf1600\n";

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

constexpr float kSmallLogitX =
    -1e6f;                   // only used to zero illegal moves after softmax
constexpr int kVisitX = 50;  // = gumbel.cc kVisit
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

int WinnerVisits(int n, int k) {  // = SearchRoot theoretical_winner_visits
  int rounds = std::max(static_cast<int>(std::log2(k)), 1), w = 0;
  for (int kt = k; kt > 1; kt /= 2)
    w += std::round(float(n) / float(rounds * kt));
  return w;
}

Arr ImprovedUnion(TreeNode* root, const Game& game, Color color, float max_n) {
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

mcts::GumbelSearchParams Params(int n, int k) {
  return mcts::GumbelSearchParams::Builder()
      .set_n(n)
      .set_k(k)
      .set_noise_scaling(1.0f)
      .set_nonroot_var_scale_prior_visits(-1)
      .build();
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

Sig Signals(TreeNode* root) {  // = miss_signals RunSearch signals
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

void Worker(nn::NNInterface* nn, int tid, int num_threads,
            const std::vector<Position>* positions,
            const std::vector<int>* sizes, std::FILE* tsv, std::FILE* arrs,
            absl::Mutex* mu) {
  nn->RegisterThread(tid);
  const uint64_t run_seed = absl::GetFlag(FLAGS_run_seed);
  const uint64_t salted =
      run_seed ^
      Mix(0x5a17ULL + static_cast<uint64_t>(absl::GetFlag(FLAGS_salt)));
  const int k = absl::GetFlag(FLAGS_arm_k);
  const bool by_idx = absl::GetFlag(FLAGS_size_by_idx);
  constexpr int kBases[4] = {200, 300, 400, 600};
  constexpr int kTotals[3] = {800, 1200, 1600};
  for (size_t j = tid; j < positions->size(); j += num_threads) {
    const Position& p = (*positions)[j];
    const int s = by_idx ? (*sizes)[p.idx]
                         : (*sizes)[SeedFor(salted, p.idx, 50) % sizes->size()];
    const uint64_t seed = SeedFor(run_seed, p.idx, 2);
    const uint64_t seed_seed = SeedFor(salted, p.idx, 100);
    std::vector<Arr> out;
    std::string line;
    int seed_n = -1;
    uint64_t fp = 0;
    bool same = true;
    Arr prior{};
    auto seeded = [&](mcts::GumbelEvaluator& ev) {
      Seeded t = MakeSeeded(ev, p, s, seed_seed);
      if (seed_n < 0) {
        seed_n = t.seed_n;
        fp = t.fp;
      }
      same = same && t.seed_n == seed_n && t.fp == fp;
      return t;
    };
    {  // pre-search stats of the seed tree (= reuse_pre_study)
      mcts::BiasCache bias_cache(0.8f, 0.3f);
      mcts::GumbelEvaluator ev(nn, tid, &bias_cache);
      Seeded t = seeded(ev);
      TreeNode* root = t.root;
      const int n_pre = root->n;
      const float q_pre = mcts::V(root), qz_pre = mcts::VOutcome(root);
      const float var_pre = n_pre < 3 ? 0.0f : root->v_outcome_var;
      const Arr pi_pre =
          n_pre > 0 ? mcts::ComputeImprovedPolicy(root, 0) : Arr{};
      const float pre_kld =
          root->n >= 1 ? mcts::ComputeKLD(pi_pre, root->move_probs) : 0.0f;
      const float qz_nn = root->init_outcome_est;
      const float nn_mcts_diff = n_pre > 0 ? std::abs(qz_nn - q_pre) : 0.0f;
      line +=
          absl::StrFormat("\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f", n_pre,
                          q_pre, qz_pre, var_pre, pre_kld, nn_mcts_diff, qz_nn);
    }
    out.push_back(Arr{});  // prior, filled after the first search
    for (int b : kBases) {
      mcts::BiasCache bias_cache(0.8f, 0.3f);
      mcts::GumbelEvaluator ev(nn, tid, &bias_cache);
      Seeded t = seeded(ev);
      core::Probability prob(seed);
      auto r1 = ev.SearchRoot(prob, t.game, t.table.get(), t.root, p.color,
                              Params(b, k));
      if (b == 400) out[0] = t.root->move_probs;
      out.push_back(r1.pi_improved);
      const Sig sig = Signals(t.root);
      int spent[4] = {r1.visits, 0, 0, 0};
      int prev = b;
      for (int i = 0; i < 3; ++i) {
        auto r = ev.SearchRoot(prob, t.game, t.table.get(), t.root, p.color,
                               Params(kTotals[i] - prev, k));
        spent[i + 1] = r.visits;
        prev = kTotals[i];
        out.push_back(ImprovedUnion(
            t.root, t.game, p.color,
            2 * std::log(static_cast<float>(WinnerVisits(kTotals[i], k) + 1))));
      }
      line += absl::StrFormat(
          "\t%d\t%d\t%d\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%d\t%d\t%.6f\t%.6f\t%."
          "6f\t%.6f\t%.6f\t%.6f\t%.6f",
          spent[0], spent[1], spent[2], spent[3], sig.root_err, sig.root_nn_q,
          sig.root_q, sig.root_var, sig.c1_n, sig.c2_n, sig.c1_q, sig.c2_q,
          sig.c1_var, sig.c2_var, sig.c1_err, sig.c2_err, sig.lcb1_minus_ucb2);
    }
    int fspent[2];
    for (int i = 0; i < 2; ++i) {
      mcts::BiasCache bias_cache(0.8f, 0.3f);
      mcts::GumbelEvaluator ev(nn, tid, &bias_cache);
      Seeded t = seeded(ev);
      core::Probability prob(seed);
      auto r = ev.SearchRoot(prob, t.game, t.table.get(), t.root, p.color,
                             Params(i == 0 ? 800 : 1600, k));
      out.push_back(r.pi_improved);
      fspent[i] = r.visits;
    }
    line += absl::StrFormat("\t%d\t%d\n", fspent[0], fspent[1]);
    CHECK_EQ(out.size(), 19u);
    absl::MutexLock l(mu);
    std::fprintf(tsv, "%d\t%d\t%d\t%d%s", p.idx, s, seed_n,
                 static_cast<int>(same), line.c_str());
    std::fflush(tsv);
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
  std::fputs(kHeader, tsv);
  std::vector<int> sizes;
  {
    std::ifstream f(absl::GetFlag(FLAGS_size_file));
    for (int x; f >> x;) sizes.push_back(x);
    CHECK(!sizes.empty());
    if (absl::GetFlag(FLAGS_size_by_idx))
      CHECK_GE(sizes.size(), positions.size());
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
