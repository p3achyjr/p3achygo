// Checks TrtEngine's pipelined steps (LaunchInference / LaunchOutputCopy /
// WaitInputsConsumed / WaitOutputs) against RunInference on real positions,
// and times both.
//   pipeline_check --engine_path=m.trt --ds_path=val.tfrecord.zz
//                  --batch_size=96 --num_batches=8
// Runs `num_batches` distinct batches through RunInference one at a time
// (reference), then through the pipelined sequence NNInterface uses, where
// batch k+1 is loaded and launched before batch k's outputs are read, and
// reports the max |diff| of every output per batch.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/check.h"
#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"
#include "cc/nn/engine/engine_factory.h"
#include "cc/nn/engine/go_dataset.h"
#include "cc/nn/engine/trt_engine.h"

ABSL_FLAG(std::string, engine_path, "", "Static TensorRT engine (.trt).");
ABSL_FLAG(std::string, ds_path, "", "Dataset (.tfrecord.zz).");
ABSL_FLAG(int, batch_size, 96, "Engine batch size.");
ABSL_FLAG(int, num_batches, 8, "Distinct batches to compare.");
ABSL_FLAG(int, reps, 500, "Timed batches per mode.");

namespace {
using namespace ::nn;

template <typename A>
float MaxDiff(const A& a, const A& b) {
  float m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

float MaxDiff(const NNInferResult& a, const NNInferResult& b) {
  return std::max({MaxDiff(a.move_logits, b.move_logits),
                   MaxDiff(a.move_probs, b.move_probs),
                   MaxDiff(a.value_probs, b.value_probs),
                   MaxDiff(a.score_probs, b.score_probs),
                   MaxDiff(a.opt_move_probs, b.opt_move_probs),
                   std::fabs(a.err2_outcome - b.err2_outcome),
                   MaxDiff(a.mcts_value_dist, b.mcts_value_dist)});
}
}  // namespace

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverityAtLeast::kInfo);
  const std::string path = absl::GetFlag(FLAGS_engine_path);
  const int B = absl::GetFlag(FLAGS_batch_size);
  const int K = absl::GetFlag(FLAGS_num_batches);
  const int reps = absl::GetFlag(FLAGS_reps);
  auto engine = TrtEngine::Create(path, B, GetVersionFromModelPath(path),
                                  /*dynamic=*/false);
  CHECK(engine->SupportsPipelining());

  std::vector<std::vector<GoFeatures>> batches;
  GoDataset ds(B, absl::GetFlag(FLAGS_ds_path));
  for (auto it = ds.begin(); it != ds.end() && (int)batches.size() < K; ++it) {
    std::vector<GoFeatures> b;
    for (const GoDataset::Row& r : *it) b.push_back(r.features);
    if ((int)b.size() == B) batches.push_back(std::move(b));
  }
  CHECK((int)batches.size() == K)
      << "dataset has " << batches.size() << " full batches, need " << K;

  // Reference: one RunInference per batch.
  std::vector<std::vector<NNInferResult>> ref(K, std::vector<NNInferResult>(B));
  for (int k = 0; k < K; ++k) {
    for (int i = 0; i < B; ++i) engine->LoadBatch(i, batches[k][i]);
    engine->RunInference(B);
    for (int i = 0; i < B; ++i) engine->GetBatch(i, ref[k][i]);
  }

  // Pipelined: the order InferRoundFreePipelined uses.
  bool ok = true;
  for (int k = 0; k <= K; ++k) {
    if (k < K) {
      if (k > 0) engine->WaitInputsConsumed();
      for (int i = 0; i < B; ++i) engine->LoadBatch(i, batches[k][i]);
      engine->LaunchInference(B);
    }
    if (k > 0) {
      engine->WaitOutputs();
      float d = 0;
      for (int i = 0; i < B; ++i) {
        NNInferResult r;
        engine->GetBatch(i, r);
        d = std::max(d, MaxDiff(r, ref[k - 1][i]));
      }
      // Same engine, same inputs: expect identical outputs.
      ok &= d == 0;
      LOG(INFO) << absl::StrFormat("batch %d: max|diff| vs RunInference %.3e",
                                   k - 1, d);
    }
    if (k < K) engine->LaunchOutputCopy();
  }

  // Timing: host-side load + copy-out included, as in self-play.
  auto load = [&](int k) {
    for (int i = 0; i < B; ++i) engine->LoadBatch(i, batches[k % K][i]);
  };
  auto read = [&]() {
    NNInferResult r;
    for (int i = 0; i < B; ++i) engine->GetBatch(i, r);
  };
  auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < reps; ++k) {
    load(k);
    engine->RunInference(B);
    read();
  }
  auto t1 = std::chrono::steady_clock::now();
  for (int k = 0; k <= reps; ++k) {
    if (k < reps) {
      if (k > 0) engine->WaitInputsConsumed();
      load(k);
      engine->LaunchInference(B);
    }
    if (k > 0) {
      engine->WaitOutputs();
      read();
    }
    if (k < reps) engine->LaunchOutputCopy();
  }
  auto t2 = std::chrono::steady_clock::now();
  LOG(INFO) << absl::StrFormat(
      "per batch (load + run + read): sync %.1f us, pipelined %.1f us",
      std::chrono::duration<double, std::micro>(t1 - t0).count() / reps,
      std::chrono::duration<double, std::micro>(t2 - t1).count() / reps);
  LOG(INFO) << (ok ? "PASS" : "FAIL") << " (pipelined == RunInference)";
  return ok ? 0 : 1;
}
