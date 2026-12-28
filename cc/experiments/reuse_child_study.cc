// 2026-11-26 (user) per-child signals + gain repeatability on the reuse_full
// trees. Same seed tree, sizes, salt and Gumbel seed as reuse_full_study, so
// p400 and pA_fix reproduce reuse_full exactly. Per position:
//   X: seed -> [pre-search child N, Q] -> Gumbel(400,16) [p400, child arrays]
//   -> +400 same RNG [pA_fix] W: seed -> Gumbel(400,16) same seed (reproduces
//   X's first search) -> +400 with an independent RNG [pA2_fix]
// Child arrays (root perspective, NaN for children without a node): N, Q (util,
// -child->v), Qnn (-child->init_util_est), Qz (-child->v_outcome), Qz_nn
// (-child->init_outcome_est), var (child v_outcome_var), err (child
// init_err_est). pols.f32: per row 12 x 362 f32: p400, pA_fix, pA2_fix, N_pre,
// Q_pre, N, Q, Qnn, Qz, Qz_nn, var, err.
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
    "idx\ts\tseed_n\tseed_same\tw_same\tspent400\tspentA2\tspentW2\n";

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

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

void ChildArrays(TreeNode* root,
                 Arr* out) {  // out[0..6]: N, Q, Qnn, Qz, Qz_nn, var, err
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    const TreeNode* c = root->child(a);
    out[0][a] = mcts::NAction(root, a);
    out[1][a] = c ? -c->v : kNaN;
    out[2][a] = c ? -c->init_util_est : kNaN;
    out[3][a] = c ? -c->v_outcome : kNaN;
    out[4][a] = c ? -c->init_outcome_est : kNaN;
    out[5][a] = c ? static_cast<float>(c->v_outcome_var) : kNaN;
    out[6][a] = c ? c->init_err_est : kNaN;
  }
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
  const int n = absl::GetFlag(FLAGS_arm_n), k = absl::GetFlag(FLAGS_arm_k);
  const float adv2 =
      2 * std::log(static_cast<float>(WinnerVisits(2 * n, k) + 1));
  for (size_t j = tid; j < positions->size(); j += num_threads) {
    const Position& p = (*positions)[j];
    const int s = (*sizes)[SeedFor(salted, p.idx, 50) % sizes->size()];
    const uint64_t seed = SeedFor(run_seed, p.idx, 2),
                   seedW = SeedFor(run_seed, p.idx, 4);
    const uint64_t seed_seed = SeedFor(salted, p.idx, 100);
    Arr out[12];
    int spent[3], seed_n;
    uint64_t fp, fp400;
    bool same = true, w_same = true;
    {  // X
      mcts::BiasCache bias_cache(0.8f, 0.3f);
      mcts::GumbelEvaluator ev(nn, tid, &bias_cache);
      Seeded t = MakeSeeded(ev, p, s, seed_seed);
      seed_n = t.seed_n;
      fp = t.fp;
      for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
        const TreeNode* c = t.root->child(a);
        out[3][a] = mcts::NAction(t.root, a);
        out[4][a] = c ? -c->v : kNaN;
      }
      core::Probability prob(seed);
      auto r1 = ev.SearchRoot(prob, t.game, t.table.get(), t.root, p.color,
                              Params(n, k));
      out[0] = r1.pi_improved;
      spent[0] = r1.visits;
      fp400 = Fingerprint(t.root).second;
      ChildArrays(t.root, &out[5]);
      auto r2 = ev.SearchRoot(prob, t.game, t.table.get(), t.root, p.color,
                              Params(n, k));
      spent[1] = r2.visits;
      out[1] = ImprovedUnion(t.root, t.game, p.color, adv2);
    }
    {  // W
      mcts::BiasCache bias_cache(0.8f, 0.3f);
      mcts::GumbelEvaluator ev(nn, tid, &bias_cache);
      Seeded t = MakeSeeded(ev, p, s, seed_seed);
      same = t.seed_n == seed_n && t.fp == fp;
      core::Probability prob(seed);
      ev.SearchRoot(prob, t.game, t.table.get(), t.root, p.color, Params(n, k));
      w_same = Fingerprint(t.root).second == fp400;
      core::Probability prob2(seedW);
      auto r2 = ev.SearchRoot(prob2, t.game, t.table.get(), t.root, p.color,
                              Params(n, k));
      spent[2] = r2.visits;
      out[2] = ImprovedUnion(t.root, t.game, p.color, adv2);
    }
    absl::MutexLock l(mu);
    std::fprintf(tsv, "%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n", p.idx, s, seed_n,
                 static_cast<int>(same), static_cast<int>(w_same), spent[0],
                 spent[1], spent[2]);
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
