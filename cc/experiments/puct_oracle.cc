// PUCT oracle (2026-11-25): the tournament search on the oracle_miss_study
// positions. For each of the first --num_examples golden records: fresh
// MctsNodeTable + BiasCache, mcts::Search with MakeSearchParams(--cfg_path)
// and a fixed root visit budget (--visits), set up as gtp::Service
// (round-free NNInterface, engine batch nn_batch_size, cache keyed on ko).
// Positions are built exactly as oracle_miss_study builds them.
//
// Outputs (--out_dir): rows.tsv (idx, move, visits, root_n, time_ms) and
// arrs.f32: per row 2 x 362 float32: child visits, child QOutcome (root
// player's view, NaN if unvisited).

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/check.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "cc/constants/constants.h"
#include "cc/core/probability.h"
#include "cc/data/tfrecord/record_reader.h"
#include "cc/eval/player_config.h"
#include "cc/game/board.h"
#include "cc/game/color.h"
#include "cc/game/game.h"
#include "cc/game/loc.h"
#include "cc/mcts/bias_cache.h"
#include "cc/mcts/node_table.h"
#include "cc/mcts/search.h"
#include "cc/mcts/tree.h"
#include "cc/nn/engine/engine_factory.h"
#include "cc/nn/nn_interface.h"
#include "cc/proto/feature_util.h"
#include "example.pb.h"

ABSL_FLAG(std::string, model_path, "", "TRT engine.");
ABSL_FLAG(std::string, chunk_path, "", "Golden chunk (.tfrecord.zz).");
ABSL_FLAG(std::string, cfg_path, "", "Player config (tournament).");
ABSL_FLAG(std::string, out_dir, "", "Output directory.");
ABSL_FLAG(int, num_examples, 1000, "First N records of the chunk.");
ABSL_FLAG(int, visits, 5000, "Root visit budget.");
ABSL_FLAG(uint64_t, seed, 20261125, "RNG seed.");

using ::game::AsLoc;
using ::game::Color;
using ::game::Game;
using ::mcts::TreeNode;
using ::tensorflow::Example;
using ::tensorflow::GetFeatureValues;

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::InitializeLog();
  const eval::PlayerSearchConfig cfg =
      eval::ParsePlayerConfigFile(absl::GetFlag(FLAGS_cfg_path));
  CHECK(cfg.round_free && cfg.num_threads_per_game > 1);
  const int num_threads = cfg.num_threads_per_game;
  const size_t cache_size =
      cfg.nn_cache_log2_size == 0 ? 0 : size_t{1} << cfg.nn_cache_log2_size;
  const int engine_batch =
      cfg.nn_batch_size > 0 ? cfg.nn_batch_size : num_threads;
  const std::string model_path = absl::GetFlag(FLAGS_model_path);
  auto nn = std::make_unique<nn::NNInterface>(
      num_threads, cache_size,
      nn::CreateEngine(nn::KindFromEnginePath(model_path), model_path,
                       engine_batch, nn::GetVersionFromModelPath(model_path)),
      engine_batch, nn::NNInterface::WakeStrategy::kGenCounter);
  nn->SetNumCacheLastMoves(0);
  nn->SetCacheKeyKo(true);

  const std::string out_dir = absl::GetFlag(FLAGS_out_dir);
  std::FILE* tsv = std::fopen((out_dir + "/rows.tsv").c_str(), "w");
  std::FILE* arrs = std::fopen((out_dir + "/arrs.f32").c_str(), "wb");
  CHECK(tsv && arrs);
  std::fputs("idx\tmove\tvisits\troot_n\ttime_ms\n", tsv);

  data::SequentialRecordReader reader(absl::GetFlag(FLAGS_chunk_path),
                                      data::RecordReaderOptions::Zlib());
  CHECK(reader.Init().ok());
  core::Probability prob(absl::GetFlag(FLAGS_seed));
  std::string record;
  for (int idx = 0; idx < absl::GetFlag(FLAGS_num_examples); ++idx) {
    CHECK(reader.ReadRecord(&record).ok());
    Example ex;
    CHECK(ex.ParseFromString(record));
    std::array<int8_t, constants::kNumBoardLocs> board;
    std::array<int16_t, constants::kNumLastMoves> last;
    const std::string& b = GetFeatureValues<std::string>("board", ex).Get(0);
    const std::string& lm =
        GetFeatureValues<std::string>("last_moves", ex).Get(0);
    const std::string& c = GetFeatureValues<std::string>("color", ex).Get(0);
    CHECK_EQ(b.size(), sizeof(board));
    CHECK_EQ(lm.size(), sizeof(last));
    std::memcpy(board.data(), b.data(), b.size());
    std::memcpy(last.data(), lm.data(), lm.size());
    Color color;
    std::memcpy(&color, c.data(), sizeof(Color));
    const float komi = GetFeatureValues<float>("komi", ex).Get(0);
    game::Board gb(komi);
    for (Color col : {BLACK, WHITE}) {
      for (int i = 0; i < constants::kNumBoardLocs; ++i) {
        if (board[i] == col) CHECK(game::MoveOk(gb.PlayMove(AsLoc(i), col)));
      }
    }
    absl::InlinedVector<game::Move, constants::kNumLastMoves> last_moves;
    for (int16_t m : last) last_moves.push_back({color, AsLoc(m)});
    Game game(gb, last_moves, /*init_mv_num=*/0);

    mcts::MctsNodeTable table;
    std::optional<mcts::BiasCache> bias;
    if (cfg.use_bias_cache) {
      bias.emplace(cfg.bias_cache_alpha, cfg.bias_cache_lambda);
    }
    TreeNode* root = table.GetOrCreate(game.board().hash(), color, false);
    mcts::Search search(nn->MakeSlot(0), bias ? &*bias : nullptr);
    mcts::Search::Params params = eval::MakeSearchParams(cfg);
    params.total_visit_budget = absl::GetFlag(FLAGS_visits);
    params.total_visit_time_ms = -1;
    const mcts::Search::Result res =
        search.Run(prob, game, &table, root, color, params);

    std::array<float, constants::kMaxMovesPerPosition> n, q;
    for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
      n[a] = mcts::NAction(root, a);
      q[a] = n[a] > 0 ? mcts::QOutcome(root, a)
                      : std::numeric_limits<float>::quiet_NaN();
    }
    std::fprintf(tsv, "%d\t%d\t%zu\t%d\t%zu\n", idx,
                 game::AsIndex(res.move, BOARD_LEN), res.num_visits,
                 static_cast<int>(root->n), res.time_ms);
    std::fwrite(n.data(), sizeof(float), n.size(), arrs);
    std::fwrite(q.data(), sizeof(float), q.size(), arrs);
    std::fflush(tsv);
    std::fflush(arrs);
    if (idx % 50 == 0)
      LOG(INFO) << "row " << idx << " visits " << res.num_visits << " ms "
                << res.time_ms;
  }
  std::fclose(tsv);
  std::fclose(arrs);
  return 0;
}
