// Visit ladder for selected positions: how many visits until a Gumbel search
// picks a given (oracle) move?
//
// --rows: golden row indices (first-N order of the chunk). For each row, each
// n in --ns and each seed s < --seeds: fresh tree, Gumbel(n, --k), noise 1.0,
// BiasCache(0.8, 0.3), NN cache off, nonroot var scale off (prod self-play).
// Output (--out_path) TSV: row, n, seed, spent, mcts_move, target_argmax,
// target_p (pi_improved at the target argmax). --pols_path: matching
// pi_improved.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/check.h"
#include "absl/log/initialize.h"
#include "absl/strings/numbers.h"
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
ABSL_FLAG(std::string, out_path, "", "Output TSV.");
ABSL_FLAG(std::string, pols_path, "",
          "If set: per TSV row, 362 float32 pi_improved (same order).");
ABSL_FLAG(std::vector<std::string>, rows, {}, "Row indices.");
ABSL_FLAG(std::vector<std::string>, ns, {}, "Visit budgets.");
ABSL_FLAG(int, seeds, 8, "Seeds per (row, n).");
ABSL_FLAG(int, k, 16, "Gumbel k.");
ABSL_FLAG(int, num_threads, 16, "Worker threads (= engine batch).");
ABSL_FLAG(uint64_t, run_seed, 20261126, "Base RNG seed.");

namespace {

using ::game::AsLoc;
using ::game::Color;
using ::game::Game;
using ::mcts::TreeNode;
using ::tensorflow::Example;
using ::tensorflow::GetFeatureValues;
using Arr = std::array<float, constants::kMaxMovesPerPosition>;

constexpr int64_t kTimeoutUs = 400;
struct Task {
  int pos;
  int n;
  int seed;
};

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

struct SearchOut {
  Arr pi_t, q, n, c0, prior;
  int spent, move;
};

SearchOut RunSearch(nn::NNInterface* nn, int tid, const Position& p, int n,
                    int k, uint64_t seed) {
  Game game = MakeGame(p);
  auto table = std::make_unique<mcts::MctsNodeTable>();
  TreeNode* root = table->GetOrCreate(game.board().hash(), p.color, false);
  mcts::BiasCache bias_cache(0.8f, 0.3f);
  mcts::GumbelEvaluator evaluator(nn, tid, &bias_cache);
  core::Probability prob(seed);
  const auto res = evaluator.SearchRoot(
      prob, game, table.get(), root, p.color,
      mcts::GumbelSearchParams::Builder()
          .set_n(n)
          .set_k(k)
          .set_noise_scaling(1.0f)
          .set_nonroot_var_scale_prior_visits(-1)  // prod self-play: off
          .build());
  SearchOut o;
  o.pi_t = res.pi_improved;
  o.c0 = mcts::ComputeImprovedPolicy(root, 0);
  o.prior = root->move_probs;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    o.n[a] = mcts::NAction(root, a);
    o.q[a] = o.n[a] > 0 ? mcts::QOutcome(root, a)
                        : std::numeric_limits<float>::quiet_NaN();
  }
  o.spent = static_cast<int>(root->n);
  o.move = game::AsIndex(res.mcts_move, BOARD_LEN);
  return o;
}

void Worker(nn::NNInterface* nn, int tid,
            const std::vector<Position>* positions,
            const std::vector<Task>* tasks, std::atomic<size_t>* next,
            std::FILE* out, std::FILE* pols, absl::Mutex* mu) {
  nn->RegisterThread(tid);
  for (size_t j = next->fetch_add(1); j < tasks->size();
       j = next->fetch_add(1)) {
    const Task& t = (*tasks)[j];
    const Position& p = (*positions)[t.pos];
    const SearchOut o = RunSearch(
        nn, tid, p, t.n, absl::GetFlag(FLAGS_k),
        SeedFor(absl::GetFlag(FLAGS_run_seed), p.idx * 1000 + t.n, t.seed));
    int am = 0;
    for (int a = 1; a < constants::kMaxMovesPerPosition; ++a)
      if (o.pi_t[a] > o.pi_t[am]) am = a;
    absl::MutexLock l(mu);
    std::fprintf(out, "%d\t%d\t%d\t%d\t%d\t%d\t%.4f\n", p.idx, t.n, t.seed,
                 o.spent, o.move, am, o.pi_t[am]);
    std::fflush(out);
    if (pols != nullptr) {
      std::fwrite(o.pi_t.data(), sizeof(float), o.pi_t.size(), pols);
      std::fflush(pols);
    }
  }
  nn->UnregisterThread(tid);
}

}  // namespace

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::InitializeLog();
  const int num_threads = absl::GetFlag(FLAGS_num_threads);
  std::vector<int> rows, ns;
  for (const auto& x : absl::GetFlag(FLAGS_rows)) {
    int v;
    CHECK(absl::SimpleAtoi(x, &v));
    rows.push_back(v);
  }
  for (const auto& x : absl::GetFlag(FLAGS_ns)) {
    int v;
    CHECK(absl::SimpleAtoi(x, &v));
    ns.push_back(v);
  }
  const int max_row = *std::max_element(rows.begin(), rows.end());
  std::vector<Position> positions;
  data::SequentialRecordReader reader(absl::GetFlag(FLAGS_chunk_path),
                                      data::RecordReaderOptions::Zlib());
  CHECK(reader.Init().ok());
  std::string record;
  for (int idx = 0; idx <= max_row; ++idx) {
    CHECK(reader.ReadRecord(&record).ok()) << "chunk ended at record " << idx;
    if (std::find(rows.begin(), rows.end(), idx) == rows.end()) continue;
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
  // Largest budgets first so the tail is short.
  std::vector<Task> tasks;
  for (int n : ns)
    for (size_t i = 0; i < positions.size(); ++i)
      for (int s = 0; s < absl::GetFlag(FLAGS_seeds); ++s)
        tasks.push_back({static_cast<int>(i), n, s});
  std::stable_sort(tasks.begin(), tasks.end(),
                   [](const Task& a, const Task& b) { return a.n > b.n; });

  const std::string model_path = absl::GetFlag(FLAGS_model_path);
  nn::NNInterface nn_interface(
      num_threads, kTimeoutUs, /*cache_size=*/0,
      nn::CreateEngine(nn::KindFromEnginePath(model_path), model_path,
                       num_threads, nn::GetVersionFromModelPath(model_path)));
  std::FILE* out = std::fopen(absl::GetFlag(FLAGS_out_path).c_str(), "w");
  CHECK(out);
  std::fputs("row\tn\tseed\tspent\tmcts_move\ttarget_argmax\ttarget_p\n", out);
  std::FILE* pols = nullptr;
  if (!absl::GetFlag(FLAGS_pols_path).empty()) {
    pols = std::fopen(absl::GetFlag(FLAGS_pols_path).c_str(), "wb");
    CHECK(pols);
  }
  absl::Mutex mu;
  std::atomic<size_t> next{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < num_threads; ++t)
    threads.emplace_back(Worker, &nn_interface, t, &positions, &tasks, &next,
                         out, pols, &mu);
  for (auto& t : threads) t.join();
  std::fclose(out);
  if (pols != nullptr) std::fclose(pols);
  return 0;
}
