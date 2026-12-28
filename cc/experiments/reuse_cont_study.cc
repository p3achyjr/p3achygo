// 2026-11-26 (user) tree-reuse pilot for the continuation study. Per position
// and per seed size s in --seed_sizes (default 0,128,256): a PUCT seed tree of
// s visits at the root (default PuctParams, fpu 0.2 root and non-root, kLcb),
// standing in for a reused subtree, rebuilt identically per arm (fingerprint
// checked). Visits are NEW visits on top of it.
//   X: seed -> Gumbel(400,16) [p400_code, p400_fix] -> second Gumbel(400,16),
//   same RNG = fresh draw [pA_code, pA_fix] Y: seed -> Gumbel(800,16)
//   [p800_code, p800_fix]
// Gumbel RNG = SeedFor(run_seed, idx, 2) (as continue_study / miss_signals), so
// s=0 X reproduces continue_study A exactly. Seed RNG = SeedFor(run_seed, idx,
// 100 + s). *_fix = completed Q over every action with N>0 (seed included),
// visit_advantage from NEW visits (400 -> 2ln(95), 800 -> 2ln(189)). pols.f32:
// per (idx, s) 6 x 362 f32 in the order above.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
ABSL_FLAG(std::string, seed_sizes, "0,128,256", "PUCT seed tree sizes.");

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
    "idx\ts\tseed_n\tseed_same\tspent400\tspentA2\tspent800\n";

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

std::vector<int> SeedSizes() {
  std::vector<int> v;
  for (absl::string_view t :
       absl::StrSplit(absl::GetFlag(FLAGS_seed_sizes), ',')) {
    int x;
    CHECK(absl::SimpleAtoi(t, &x));
    v.push_back(x);
  }
  return v;
}

void Worker(nn::NNInterface* nn, int tid, int num_threads,
            const std::vector<Position>* positions, std::FILE* tsv,
            std::FILE* arrs, absl::Mutex* mu) {
  nn->RegisterThread(tid);
  const uint64_t run_seed = absl::GetFlag(FLAGS_run_seed);
  const int n = absl::GetFlag(FLAGS_arm_n), k = absl::GetFlag(FLAGS_arm_k);
  const float adv1 = 2 * std::log(static_cast<float>(WinnerVisits(n, k) + 1));
  const float adv2 =
      2 * std::log(static_cast<float>(WinnerVisits(2 * n, k) + 1));
  const std::vector<int> sizes = SeedSizes();
  std::vector<std::pair<int, int>> jobs;  // (position index, seed size)
  for (size_t j = 0; j < positions->size(); ++j)
    for (int s : sizes) jobs.push_back({static_cast<int>(j), s});
  for (size_t jj = tid; jj < jobs.size(); jj += num_threads) {
    const Position& p = (*positions)[jobs[jj].first];
    const int s = jobs[jj].second;
    const uint64_t seed = SeedFor(run_seed, p.idx, 2),
                   seed_seed = SeedFor(run_seed, p.idx, 100 + s);
    Arr out[6];
    int spent[3], seed_n;
    uint64_t fp;
    bool same;
    {  // X (own bias cache + evaluator: a shared BiasCache made the Y seed tree
       // differ)
      mcts::BiasCache bias_cache(0.8f, 0.3f);
      mcts::GumbelEvaluator ev(nn, tid, &bias_cache);
      Seeded t = MakeSeeded(ev, p, s, seed_seed);
      seed_n = t.seed_n;
      fp = t.fp;
      core::Probability prob(seed);
      auto r1 = ev.SearchRoot(prob, t.game, t.table.get(), t.root, p.color,
                              Params(n, k));
      out[0] = r1.pi_improved;
      spent[0] = t.root->n - t.seed_n;
      out[1] = ImprovedUnion(t.root, t.game, p.color, adv1);
      const int n1 = t.root->n;
      auto r2 = ev.SearchRoot(prob, t.game, t.table.get(), t.root, p.color,
                              Params(n, k));
      out[2] = r2.pi_improved;
      spent[1] = t.root->n - n1;
      out[3] = ImprovedUnion(t.root, t.game, p.color, adv2);
    }
    {  // Y
      mcts::BiasCache bias_cache(0.8f, 0.3f);
      mcts::GumbelEvaluator ev(nn, tid, &bias_cache);
      Seeded t = MakeSeeded(ev, p, s, seed_seed);
      same = t.seed_n == seed_n && t.fp == fp;
      core::Probability prob(seed);
      auto r = ev.SearchRoot(prob, t.game, t.table.get(), t.root, p.color,
                             Params(2 * n, k));
      out[4] = r.pi_improved;
      spent[2] = t.root->n - t.seed_n;
      out[5] = ImprovedUnion(t.root, t.game, p.color, adv2);
    }
    absl::MutexLock l(mu);
    std::fprintf(tsv, "%d\t%d\t%d\t%d\t%d\t%d\t%d\n", p.idx, s, seed_n,
                 static_cast<int>(same), spent[0], spent[1], spent[2]);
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
  absl::Mutex mu;
  std::vector<std::thread> threads;
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back(Worker, &nn_interface, t, num_threads, &positions, tsv,
                         arrs, &mu);
  }
  for (auto& t : threads) t.join();
  std::fclose(tsv);
  std::fclose(arrs);
  return 0;
}
