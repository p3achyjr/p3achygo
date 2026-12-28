// 2026-11-30 (user) sigma x non-root lever study. Per position, FRESH tree (no
// seed tree), Gumbel(n, 16), n in {200, 400, 600, 800}, Gumbel seed
// SeedFor(run_seed, idx, 2) for every arm, nonroot var scaling off (=
// reuse_grid_study). Arms (study hooks in gumbel.h): puct = production (PUCT
// below root); gmain = paper non-root policy (GumbelNonRootSearchPolicy) with
// the production 2 ln(max child n) sigma at non-root nodes; gpaper = paper
// non-root policy with paper sigma (kVisit + max child visits) at non-root
// nodes. Each search writes two root targets: main sigma (2 ln(winner visits +
// 1)) and paper sigma (max root child visits); only the gpaper search itself
// depends on the hook. pols.f32 per row 25 x 362 f32: prior, then for arm in
// (puct, gmain, gpaper), n in (200,400,600,800): [main, paper].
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
ABSL_FLAG(std::string, chunk_path, "", "Chunk (.tfrecord.zz).");
ABSL_FLAG(std::string, out_dir, "", "Output directory.");
ABSL_FLAG(int, num_examples, 500, "First N records of the chunk.");
ABSL_FLAG(int, num_threads, 64, "Worker threads (= engine batch).");
ABSL_FLAG(int, arm_k, 16, "Arm k.");
ABSL_FLAG(uint64_t, run_seed, 20261130, "Base RNG seed.");

namespace {

using ::game::AsLoc;
using ::game::Color;
using ::game::Game;
using ::mcts::TreeNode;
using ::tensorflow::Example;
using ::tensorflow::GetFeatureValues;
using Arr = std::array<float, constants::kMaxMovesPerPosition>;

constexpr int64_t kTimeoutUs = 400;
constexpr int kNs[4] = {200, 400, 600, 800};
constexpr const char* kArms[3] = {"puct", "gmain", "gpaper"};

std::string Header() {
  std::string h = "idx";
  for (const char* a : kArms)
    for (int n : kNs)
      h += absl::StrFormat("\tvis_%s_%d\tmove_%s_%d", a, n, a, n);
  return h + "\n";
}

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

void Worker(nn::NNInterface* nn, int tid, int num_threads,
            const std::vector<Position>* positions, std::FILE* tsv,
            std::FILE* arrs, absl::Mutex* mu) {
  nn->RegisterThread(tid);
  const uint64_t run_seed = absl::GetFlag(FLAGS_run_seed);
  const int k = absl::GetFlag(FLAGS_arm_k);
  for (size_t j = tid; j < positions->size(); j += num_threads) {
    const Position& p = (*positions)[j];
    const uint64_t seed = SeedFor(run_seed, p.idx, 2);
    std::vector<Arr> out(1);
    std::string line;
    for (int arm = 0; arm < 3; ++arm) {
      for (int n : kNs) {
        mcts::BiasCache bias_cache(0.8f, 0.3f);
        mcts::GumbelEvaluator ev(nn, tid, &bias_cache);
        Game game = MakeGame(p);
        mcts::MctsNodeTable table;
        TreeNode* root = table.GetOrCreate(game.board().hash(), p.color, false);
        core::Probability prob(seed);
        Arr alt{};
        mcts::g_nonroot_gumbel = arm > 0;
        mcts::g_paper_sigma = arm == 2;
        mcts::g_alt_pi = &alt;
        auto r = ev.SearchRoot(prob, game, &table, root, p.color,
                               mcts::GumbelSearchParams::Builder()
                                   .set_n(n)
                                   .set_k(k)
                                   .set_noise_scaling(1.0f)
                                   .set_nonroot_var_scale_prior_visits(-1)
                                   .build());
        mcts::g_nonroot_gumbel = false;
        mcts::g_paper_sigma = false;
        mcts::g_alt_pi = nullptr;
        if (arm == 0 && n == 200) out[0] = root->move_probs;
        if (arm == 2) {
          out.push_back(alt);
          out.push_back(r.pi_improved);
        } else {
          out.push_back(r.pi_improved);
          out.push_back(alt);
        }
        line += absl::StrFormat("\t%d\t%d", r.visits,
                                static_cast<int>(r.mcts_move));
      }
    }
    CHECK_EQ(out.size(), 25u);
    absl::MutexLock l(mu);
    std::fprintf(tsv, "%d%s\n", p.idx, line.c_str());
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
  std::fputs(Header().c_str(), tsv);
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
