/*
 * Main function for self-play binary.
 */

#include <sys/stat.h>

#include <cctype>
#include <chrono>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/hash/hash.h"
#include "absl/log/check.h"
#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"
#include "cc/constants/constants.h"
#include "cc/core/filepath.h"
#include "cc/nn/engine/engine_factory.h"
#include "cc/nn/nn_interface.h"
#include "cc/recorder/dir.h"
#include "cc/recorder/game_recorder.h"
#include "cc/selfplay/fork_manager.h"
#include "cc/selfplay/reuse_buffer.h"
#include "cc/selfplay/self_play_thread.h"

ABSL_FLAG(std::string, model_path, "", "Path to model.");
ABSL_FLAG(int, num_threads, 1, "Number of threads to use.");
ABSL_FLAG(bool, nn_round_free, false,
          "Round-free NNInterface: threads queue rows at any time, the "
          "inference thread runs up to --nn_engine_batch queued rows. With "
          "--nn_dynamic_engine, needs a TRT engine with a dynamic batch dim.");
ABSL_FLAG(bool, nn_dynamic_engine, true,
          "Round-free only: run only the queued rows (dynamic TRT shapes, no "
          "CUDA graphs). false = static engine at --nn_engine_batch with CUDA "
          "graphs; rows past the queued ones are computed and dropped.");
ABSL_FLAG(int, nn_engine_batch, 0,
          "Round-free only: max rows per engine run (0 = --num_threads).");
ABSL_FLAG(bool, nn_rf_pipeline, false,
          "Round-free only (static engine, --nonn_dynamic_engine): queue the "
          "next batch on the GPU while the previous one runs. Needs "
          "--num_threads > --nn_engine_batch (2x fills every batch). The batch "
          "fill wait (--nn_timeout_us) then overlaps the running batch, so it "
          "can be longer (3000 tested with a ~4.6 ms engine).");
ABSL_FLAG(int, stats_interval_s, 30,
          "Log total moves played every this many seconds (0 = off).");
ABSL_FLAG(int, nn_timeout_us, 400,
          "NNInterface batching timeout (us): how long the inference thread "
          "waits for every search thread to load a leaf before running a "
          "partial batch. Tune to the engine's per-batch inference time.");
ABSL_FLAG(std::string, recorder_path, "",
          "Path to write SGF files and TF examples. 'sgf' and 'chunks' are "
          "appended to the path.");
ABSL_FLAG(int, flush_interval, 128, "Number of games to buffer before flush.");
ABSL_FLAG(std::string, surprise_weighting, "legacy",
          "Policy-surprise frequency weighting: legacy | banded "
          "(see recorder::SurpriseWeighting).");
ABSL_FLAG(int, max_moves, 600, "Maximum number of moves per game.");
ABSL_FLAG(int, gen, 0, "Model generation we are generating games from.");
ABSL_FLAG(std::string, id, "", "Worker ID.");

// MCTS knobs.
ABSL_FLAG(int, gumbel_selected_k, 8,
          "Number of High Playout Cap Randomization moves to sample.");
ABSL_FLAG(int, gumbel_selected_n, 128,
          "Number of High Playout Cap Randomization visits.");
ABSL_FLAG(int, gumbel_default_k, 5,
          "Number of Low Playout Cap Randomization moves to sample.");
ABSL_FLAG(int, gumbel_default_n, 32,
          "Number of Low Playout Cap Randomization visits.");
ABSL_FLAG(
    float, use_seen_state_prob, 0.2f,
    "Probability of drawing the initial game state from the reuse buffer.");
ABSL_FLAG(float, sel_mult_base, 0.0f,
          "Base multiplier for training position selection probability. "
          "Enables signal-based sampling (|NN-MCTS| and top1/2 Q gap). "
          "0 disables (falls back to flat probability).");
ABSL_FLAG(float, sel_mult_scale_factor, 1.0f,
          "Scale factor [0,1] applied to all sel_mult signal components. "
          "0 = signals have no effect; 1 = full effect.");
ABSL_FLAG(float, bias_cache_lambda, 0.0f,
          "Bias cache lambda (adjustment scale). 0 disables bias cache.");
ABSL_FLAG(float, bias_cache_alpha, 0.8f,
          "Bias cache alpha (visit count attenuation exponent).");
ABSL_FLAG(int, nonroot_var_scale_prior_visits, 10,
          "Prior visits for nonroot PUCT var-scaling. -1 disables.");
ABSL_FLAG(std::string, sel_mult_calibration_file, "",
          "Path to key=value file with per-generation sel_mult thresholds. "
          "Written by the Python RL loop from .stats files. If empty, "
          "hardcoded defaults in SelMultCalibration are used.");
ABSL_FLAG(bool, early_stopping_enabled, false,
          "Whether to enable stopping search early.");
ABSL_FLAG(std::string, sgfpos_path, "",
          "Path to the sgfpos start positions (see LoadSgfPos). If empty, no "
          "games start from sgfpos positions.");

selfplay::SelMultCalibration ParseCalibrationFile(const std::string& path) {
  selfplay::SelMultCalibration calib;
  if (path.empty()) return calib;

  std::ifstream f(path);
  if (!f.is_open()) {
    LOG(WARNING) << "Could not open --sel_mult_calibration_file: " << path
                 << ". Using defaults.";
    return calib;
  }

  // File format: "field.percentile=value" per line, e.g.
  //   v_outcome_stddev.p50=0.090000
  //   pre_kld.p70=0.310000
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    auto eq = line.find('=');
    if (eq == std::string::npos) continue;
    const std::string key = line.substr(0, eq);
    const float val = std::stof(line.substr(eq + 1));
    auto dot = key.find('.');
    if (dot == std::string::npos) {
      LOG(WARNING) << "Unknown calibration key format (expected field.pct): "
                   << key;
      continue;
    }
    const std::string field = key.substr(0, dot);
    const std::string pct = key.substr(dot + 1);
    if (field == "v_outcome_stddev") {
      calib.v_outcome_stddev[pct] = val;
    } else if (field == "v_outcome_stddev_adj") {
      calib.v_outcome_stddev_adj[pct] = val;
    } else if (field == "pre_kld") {
      calib.pre_kld[pct] = val;
    } else if (field == "nn_mcts_diff") {
      calib.nn_mcts_diff[pct] = val;
    } else if (field == "expected_std" && pct.size() > 1 && pct[0] == 'n') {
      // pct is "n0", "n5", "n10", etc. — visit_count_pre bin.
      try {
        calib.expected_std_by_n[std::stoi(pct.substr(1))] = val;
      } catch (...) {
      }
    }
    // Unknown fields are silently ignored (forward-compatibility).
  }

  LOG(INFO) << "Loaded sel_mult calibration from " << path;
  return calib;
}

void WaitForSignal() {
  // any line from stdin is a shutdown signal.
  std::string signal;
  std::getline(std::cin, signal);

  LOG(INFO) << "Self-Play received shutdown signal. Shutting down...";
  selfplay::SignalStop();
}

namespace {
// Loads sgfpos start positions. One position per line:
//   TYPE ID KOMI MOVE...
// TYPE is `blunder` or `osc`; MOVEs are GTP coordinates (or `pass`) played
// from the empty board, Black first. Lines starting with '#' are ignored.
std::vector<selfplay::SgfPos> LoadSgfPos(const std::string& path) {
  static constexpr char kCols[] = "ABCDEFGHJKLMNOPQRST";
  std::vector<selfplay::SgfPos> positions;
  if (path.empty()) return positions;
  std::ifstream f(path);
  CHECK(f.is_open()) << "Could not open --sgfpos_path " << path;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    std::string type, id, mv;
    float komi;
    CHECK(ss >> type >> id >> komi) << "Bad sgfpos line: " << line;
    CHECK(type == "blunder" || type == "osc") << "Bad sgfpos type: " << line;
    game::Board board(komi);
    absl::InlinedVector<game::Move, constants::kNumLastMoves> last_moves(
        constants::kNumLastMoves, game::kNoopMove);
    game::Color color = BLACK;
    int move_num = 0;
    while (ss >> mv) {
      game::Loc loc = game::kPassLoc;
      if (mv != "pass") {
        const char* col = std::strchr(kCols, std::toupper(mv[0]));
        CHECK(col != nullptr && mv[0] != '\0')
            << "Bad move " << mv << " in " << id;
        const int row = std::stoi(mv.substr(1));
        CHECK(row >= 1 && row <= BOARD_LEN)
            << "Bad move " << mv << " in " << id;
        loc = game::Loc{BOARD_LEN - row, static_cast<int>(col - kCols)};
      }
      CHECK(game::MoveOk(board.PlayMove(loc, color)))
          << "Illegal move " << move_num << " (" << mv << ") in " << id;
      last_moves.erase(last_moves.begin());
      last_moves.emplace_back(game::Move{color, loc});
      color = game::OppositeColor(color);
      ++move_num;
    }
    const bool blunder = type == "blunder";
    positions.push_back(selfplay::SgfPos{
        blunder ? selfplay::SgfPos::Type::kBlunder
                : selfplay::SgfPos::Type::kOsc,
        id,
        selfplay::InitState{board, last_moves, color, move_num,
                            blunder
                                ? selfplay::FirstMoveBehavior::kForceFullSearch
                                : selfplay::FirstMoveBehavior::kPlay,
                            selfplay::InitState::Kind::kSgfPos}});
  }
  return positions;
}
}  // namespace

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);

  std::string model_path = absl::GetFlag(FLAGS_model_path);
  if (model_path == "") {
    LOG(ERROR) << "No Model Path (--model_path) specified.";
    return 1;
  }

  core::FilePath recorder_path(absl::GetFlag(FLAGS_recorder_path));
  if (recorder_path == "") {
    LOG(WARNING) << "No Recorder Path Specified. SGF and TF files will be "
                    "written to /tmp/";
    recorder_path = "/tmp/";
  }

  std::string worker_id = absl::GetFlag(FLAGS_id);
  if (worker_id == "") {
    LOG(ERROR) << "No Worker ID (--id) specified.";
    return 1;
  }

  int perms =
      S_IRUSR | S_IWUSR | S_IXUSR | S_IRGRP | S_IXGRP | S_IROTH | S_IXOTH;
  mkdir((recorder_path / recorder::kSgfDir).c_str(), perms);
  mkdir((recorder_path / recorder::kChunkDir).c_str(), perms);

  int num_threads = absl::GetFlag(FLAGS_num_threads);
  if (num_threads > constants::kMaxNumThreads) {
    LOG(ERROR) << "Requesting " << num_threads << " threads, but only up to "
               << constants::kMaxNumThreads << " is supported.";
    return 1;
  }

  LOG(INFO) << "Max Hardware Concurrency: "
            << std::thread::hardware_concurrency() << ". Using " << num_threads
            << " threads.";

  // initialize NN evaluator.
  const bool round_free = absl::GetFlag(FLAGS_nn_round_free);
  const int engine_batch = absl::GetFlag(FLAGS_nn_engine_batch) > 0
                               ? absl::GetFlag(FLAGS_nn_engine_batch)
                               : num_threads;
  std::unique_ptr<nn::Engine> engine =
      nn::CreateEngine(nn::KindFromEnginePath(model_path), model_path,
                       round_free ? engine_batch : num_threads,
                       nn::GetVersionFromModelPath(model_path),
                       round_free && absl::GetFlag(FLAGS_nn_dynamic_engine));
  std::unique_ptr<nn::NNInterface> nn_interface =
      round_free
          ? std::make_unique<nn::NNInterface>(
                num_threads, constants::kDefaultNNCacheSize, std::move(engine),
                engine_batch, nn::NNInterface::WakeStrategy::kGenCounter,
                absl::GetFlag(FLAGS_nn_timeout_us),
                absl::GetFlag(FLAGS_nn_rf_pipeline))
          : std::make_unique<nn::NNInterface>(
                num_threads, absl::GetFlag(FLAGS_nn_timeout_us),
                constants::kDefaultNNCacheSize, std::move(engine));
  // Key the NN cache on {color, board hash, komi, simple-ko point}: no move
  // history.
  nn_interface->SetNumCacheLastMoves(0);
  nn_interface->SetCacheKeyKo(true);

  // initialize serialization objects.
  const std::string surprise_weighting_name =
      absl::GetFlag(FLAGS_surprise_weighting);
  CHECK(surprise_weighting_name == "legacy" ||
        surprise_weighting_name == "banded")
      << "--surprise_weighting must be legacy or banded, got "
      << surprise_weighting_name;
  const recorder::SurpriseWeighting surprise_weighting =
      surprise_weighting_name == "banded"
          ? recorder::SurpriseWeighting::kBanded
          : recorder::SurpriseWeighting::kLegacy;
  LOG(INFO) << "Surprise weighting: " << surprise_weighting_name;
  std::unique_ptr<recorder::GameRecorder> game_recorder =
      recorder::GameRecorder::Create(
          recorder_path, num_threads, absl::GetFlag(FLAGS_flush_interval),
          absl::GetFlag(FLAGS_gen), worker_id, surprise_weighting);

  // initialize reuse buffer.
  auto reuse_buffer = std::make_unique<selfplay::GoExploitReuseBuffer>();
  LOG(INFO) << "Reuse Buffer=" << reuse_buffer->Name()
            << "  use_seen_state_prob="
            << absl::GetFlag(FLAGS_use_seen_state_prob);

  const selfplay::ForkManager::Params fork_params;
  const std::vector<selfplay::SgfPos> sgfpos =
      LoadSgfPos(absl::GetFlag(FLAGS_sgfpos_path));
  LOG(INFO) << "Loaded " << sgfpos.size() << " sgfpos positions from '"
            << absl::GetFlag(FLAGS_sgfpos_path) << "'";

  LOG(INFO) << "========== Self-Play Config ==========";
  LOG(INFO) << "  gumbel_selected: n=" << absl::GetFlag(FLAGS_gumbel_selected_n)
            << "  k=" << absl::GetFlag(FLAGS_gumbel_selected_k);
  LOG(INFO) << "  gumbel_default:  n=" << absl::GetFlag(FLAGS_gumbel_default_n)
            << "  k=" << absl::GetFlag(FLAGS_gumbel_default_k);
  LOG(INFO) << "  sel_mult_base=" << absl::GetFlag(FLAGS_sel_mult_base)
            << "  sel_mult_scale_factor="
            << absl::GetFlag(FLAGS_sel_mult_scale_factor);
  LOG(INFO) << "  bias_cache_lambda=" << absl::GetFlag(FLAGS_bias_cache_lambda)
            << "  bias_cache_alpha=" << absl::GetFlag(FLAGS_bias_cache_alpha);
  LOG(INFO) << "  nonroot_var_scale_prior_visits="
            << absl::GetFlag(FLAGS_nonroot_var_scale_prior_visits);
  LOG(INFO) << "  fork_probs (per fresh game):  early="
            << fork_params.early_fork_prob
            << "  late=" << fork_params.late_fork_prob
            << "  sampleT1=" << fork_params.sample_policy_t1_prob
            << "  sampleT2=" << fork_params.sample_policy_t2_prob
            << "  sampleRandom=" << fork_params.sample_random_prob
            << "  regret=" << fork_params.regret_prob
            << "  uniform=" << fork_params.uniform_prob
            << (fork_params.uniform_enabled ? "" : " (disabled)");
  LOG(INFO) << "=======================================";

  std::vector<std::string> sink_names;
  for (int thread_id = 0; thread_id < num_threads; ++thread_id) {
    sink_names.push_back(
        absl::StrFormat("/tmp/thread%d_%s_log.txt", thread_id, worker_id));
  }
  const bool disable_sel_mult =
      absl::GetFlag(FLAGS_sel_mult_scale_factor) == 0 ||
      absl::GetFlag(FLAGS_sel_mult_base) == 0;
  selfplay::SelMultCalibration calibration =
      disable_sel_mult ? selfplay::SelMultCalibration{}
                       : ParseCalibrationFile(
                             absl::GetFlag(FLAGS_sel_mult_calibration_file));
  if (disable_sel_mult) {
    LOG(INFO) << "SelMult Scaling Disabled.";
  } else {
    LOG(INFO) << "======= SelMult Calibration =======";
    LOG(INFO) << "  v_outcome_stddev: p50="
              << calibration.get(calibration.v_outcome_stddev, "p50", 0.090f)
              << "  p60="
              << calibration.get(calibration.v_outcome_stddev, "p60", 0.130f)
              << "  p95="
              << calibration.get(calibration.v_outcome_stddev, "p95", 0.374f);
    LOG(INFO) << "  pre_kld: p05="
              << calibration.get(calibration.pre_kld, "p05", 0.0002f)
              << "  p20=" << calibration.get(calibration.pre_kld, "p20", 0.019f)
              << "  p35=" << calibration.get(calibration.pre_kld, "p35", 0.038f)
              << "  p70=" << calibration.get(calibration.pre_kld, "p70", 0.310f)
              << "  p95="
              << calibration.get(calibration.pre_kld, "p95", 1.166f);
    LOG(INFO) << "  Sel Mult Base=" << absl::GetFlag(FLAGS_sel_mult_base)
              << "  Scale=" << absl::GetFlag(FLAGS_sel_mult_scale_factor);
    LOG(INFO) << "=====================================";
  }

  std::vector<std::thread> threads;
  for (int thread_id = 0; thread_id < num_threads; ++thread_id) {
    size_t seed = absl::HashOf(worker_id, thread_id);
    std::thread thread(
        selfplay::Run, seed, thread_id, nn_interface.get(), game_recorder.get(),
        reuse_buffer.get(), sink_names[thread_id],
        selfplay::SPConfig{
            absl::GetFlag(FLAGS_max_moves),
            selfplay::GumbelParams{absl::GetFlag(FLAGS_gumbel_selected_n),
                                   absl::GetFlag(FLAGS_gumbel_selected_k)},
            selfplay::GumbelParams{absl::GetFlag(FLAGS_gumbel_default_n),
                                   absl::GetFlag(FLAGS_gumbel_default_k)},
            absl::GetFlag(FLAGS_use_seen_state_prob),
            absl::GetFlag(FLAGS_sel_mult_base),
            absl::GetFlag(FLAGS_sel_mult_scale_factor),
            absl::GetFlag(FLAGS_bias_cache_lambda),
            absl::GetFlag(FLAGS_bias_cache_alpha),
            absl::GetFlag(FLAGS_nonroot_var_scale_prior_visits), fork_params,
            calibration, absl::GetFlag(FLAGS_early_stopping_enabled), sgfpos});
    threads.emplace_back(std::move(thread));
  }

  LOG(INFO) << "Spawned " << num_threads << " threads.";

  const int stats_interval_s = absl::GetFlag(FLAGS_stats_interval_s);
  std::thread stats_thread([stats_interval_s] {
    if (stats_interval_s <= 0) return;
    const auto start = std::chrono::steady_clock::now();
    auto next = start;
    while (selfplay::IsRunning()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      const auto now = std::chrono::steady_clock::now();
      if (now < next) continue;
      next += std::chrono::seconds(stats_interval_s);
      LOG(INFO) << absl::StrFormat(
          "SPSTATS t=%.1f moves=%d",
          std::chrono::duration<double>(now - start).count(),
          selfplay::NumMovesPlayed());
    }
  });

  // Block until we receive signal from stdin.
  WaitForSignal();
  stats_thread.join();

  for (auto& thread : threads) {
    thread.join();
  }

  // Delete logfiles
  for (const auto& sink_name : sink_names) {
    std::remove(sink_name.c_str());
  }

  LOG(INFO) << "Self-Play Done!";
  return 0;
}
