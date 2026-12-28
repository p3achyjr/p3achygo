// Oracle-miss study: what does a self-play 400/16 Gumbel search miss?
//
// For each golden position: a fresh-tree oracle Gumbel(oracle_n, oracle_k)
// and a fresh-tree arm Gumbel(arm_n, arm_k), independent RNG seeds, each with
// its own BiasCache(0.8, 0.3), NN cache off, noise 1.0, nonroot var scale off.
//
// Outputs (in --out_dir):
//   rows.tsv: one row per position (kHeader).
//   arrs.f32: per row 8 x 362 float32: prior, oracle_t, arm_t, oracle_q,
//     oracle_n, arm_q, arm_n, oracle_c0. *_t = GumbelResult::pi_improved (the
//     training target); *_q = QOutcome (root player's view, NaN if unvisited);
//     *_n = child visits; oracle_c0 = ComputeImprovedPolicy(root, 0).
//   pos.bin: per row int8 board[361], int16 last_moves[5], int8 color,
//     f32 komi (for drawing).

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
#include <vector>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/check.h"
#include "absl/log/initialize.h"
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
ABSL_FLAG(int, oracle_n, 5000, "Oracle visits.");
ABSL_FLAG(int, oracle_k, 32, "Oracle k.");
ABSL_FLAG(int, arm_n, 400, "Arm visits.");
ABSL_FLAG(int, arm_k, 16, "Arm k.");
ABSL_FLAG(uint64_t, run_seed, 20261125, "Base RNG seed.");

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
    "idx\tcolor\tstones\tkomi\toracle_spent\tarm_spent\toracle_move\t"
    "arm_move\n";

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

void Worker(nn::NNInterface* nn, int tid, int num_threads,
            const std::vector<Position>* positions, std::FILE* tsv,
            std::FILE* arrs, std::FILE* pos, absl::Mutex* mu) {
  nn->RegisterThread(tid);
  const uint64_t run_seed = absl::GetFlag(FLAGS_run_seed);
  for (size_t j = tid; j < positions->size(); j += num_threads) {
    const Position& p = (*positions)[j];
    const SearchOut o =
        RunSearch(nn, tid, p, absl::GetFlag(FLAGS_oracle_n),
                  absl::GetFlag(FLAGS_oracle_k), SeedFor(run_seed, p.idx, 1));
    const SearchOut a =
        RunSearch(nn, tid, p, absl::GetFlag(FLAGS_arm_n),
                  absl::GetFlag(FLAGS_arm_k), SeedFor(run_seed, p.idx, 2));
    int stones = 0;
    for (int8_t c : p.board) stones += c != EMPTY;
    absl::MutexLock l(mu);
    std::fprintf(tsv, "%d\t%d\t%d\t%.1f\t%d\t%d\t%d\t%d\n", p.idx,
                 static_cast<int>(p.color), stones, p.komi, o.spent, a.spent,
                 o.move, a.move);
    for (const Arr* x :
         {&o.prior, &o.pi_t, &a.pi_t, &o.q, &o.n, &a.q, &a.n, &o.c0}) {
      std::fwrite(x->data(), sizeof(float), x->size(), arrs);
    }
    const int8_t color = static_cast<int8_t>(p.color);
    std::fwrite(p.board.data(), 1, p.board.size(), pos);
    std::fwrite(p.last_moves.data(), 2, p.last_moves.size(), pos);
    std::fwrite(&color, 1, 1, pos);
    std::fwrite(&p.komi, 4, 1, pos);
    std::fflush(tsv);
    std::fflush(arrs);
    std::fflush(pos);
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
  std::FILE* arrs = std::fopen((out_dir + "/arrs.f32").c_str(), "wb");
  std::FILE* pos = std::fopen((out_dir + "/pos.bin").c_str(), "wb");
  CHECK(tsv && arrs && pos);
  std::fputs(kHeader, tsv);
  absl::Mutex mu;
  std::vector<std::thread> threads;
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back(Worker, &nn_interface, t, num_threads, &positions, tsv,
                         arrs, pos, &mu);
  }
  for (auto& t : threads) t.join();
  std::fclose(tsv);
  std::fclose(arrs);
  std::fclose(pos);
  return 0;
}
