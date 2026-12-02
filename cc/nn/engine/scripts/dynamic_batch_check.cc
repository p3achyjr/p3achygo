// Checks TrtEngine dynamic-batch mode against the static (full-batch) mode on
// real positions, and times both.
//   dynamic_batch_check --engine_path=m.trt --ds_path=val.tfrecord.zz
//                       --batch_size=100
// For each n: loads the first n rows into the dynamic engine, runs
// RunInference(n), and reports the max |diff| of every output against the
// static engine's full-batch run on the same rows.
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

ABSL_FLAG(std::string, engine_path, "", "TensorRT engine (.trt).");
ABSL_FLAG(std::string, ds_path, "", "Dataset (.tfrecord.zz).");
ABSL_FLAG(int, batch_size, 100, "Max batch size.");
ABSL_FLAG(int, reps, 200, "Timing repetitions per batch size.");

namespace {
using namespace ::nn;

template <typename A>
float MaxDiff(const A& a, const A& b) {
  float m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

double TimeUs(Engine* e, int n, int reps) {
  e->RunInference(n);
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i) e->RunInference(n);
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
}
}  // namespace

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverityAtLeast::kInfo);
  const std::string path = absl::GetFlag(FLAGS_engine_path);
  const int B = absl::GetFlag(FLAGS_batch_size);
  const int reps = absl::GetFlag(FLAGS_reps);
  const int version = GetVersionFromModelPath(path);
  auto stat = TrtEngine::Create(path, B, version, /*dynamic=*/false);
  auto dyn = TrtEngine::Create(path, B, version, /*dynamic=*/true);

  GoDataset ds(B, absl::GetFlag(FLAGS_ds_path));
  const std::vector<GoDataset::Row>& rows = *ds.begin();
  CHECK(static_cast<int>(rows.size()) == B) << rows.size();

  std::vector<NNInferResult> ref(B);
  for (int i = 0; i < B; ++i) stat->LoadBatch(i, rows[i].features);
  stat->RunInference(B);
  for (int i = 0; i < B; ++i) stat->GetBatch(i, ref[i]);

  std::vector<int> ns = {1, 2, 7, B / 2, B - 1, B};
  bool ok = true;
  for (int n : ns) {
    // Fill rows >= n with other positions so stale rows cannot leak in.
    for (int i = 0; i < B; ++i) dyn->LoadBatch(i, rows[(i + 13) % B].features);
    for (int i = 0; i < n; ++i) dyn->LoadBatch(i, rows[i].features);
    dyn->RunInference(n);
    float pi = 0, val = 0, score = 0, opt = 0, err = 0, dist = 0;
    for (int i = 0; i < n; ++i) {
      NNInferResult r;
      dyn->GetBatch(i, r);
      pi = std::max(pi, MaxDiff(r.move_probs, ref[i].move_probs));
      val = std::max(val, MaxDiff(r.value_probs, ref[i].value_probs));
      score = std::max(score, MaxDiff(r.score_probs, ref[i].score_probs));
      opt = std::max(opt, MaxDiff(r.opt_move_probs, ref[i].opt_move_probs));
      err = std::max(err, std::fabs(r.err2_outcome - ref[i].err2_outcome));
      dist = std::max(dist, MaxDiff(r.mcts_value_dist, ref[i].mcts_value_dist));
    }
    const float worst = std::max({pi, val, score, opt, err, dist});
    ok &= worst < 1e-2f;
    LOG(INFO) << absl::StrFormat(
        "n=%3d max|diff| policy %.2e value %.2e score %.2e opt %.2e err2 %.2e "
        "vdist %.2e",
        n, pi, val, score, opt, err, dist);
  }

  LOG(INFO) << absl::StrFormat("static  RunInference(%d): %.1f us", B,
                               TimeUs(stat.get(), B, reps));
  for (int n : ns) {
    LOG(INFO) << absl::StrFormat("dynamic RunInference(%d): %.1f us", n,
                                 TimeUs(dyn.get(), n, reps));
  }
  LOG(INFO) << (ok ? "PASS" : "FAIL") << " (tolerance 1e-2)";
  return ok ? 0 : 1;
}
