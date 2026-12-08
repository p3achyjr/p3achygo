#include "cc/nn/engine/trt_engine.h"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <sstream>
#include <unordered_map>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "cc/constants/constants.h"
#include "cc/core/vmath.h"
#include "cc/nn/engine/buf_utils.h"
#include "cc/nn/engine/trt_logger.h"
#include "cc/nn/engine/trt_names.h"

namespace nn {
namespace {
namespace nv = ::nvinfer1;
using namespace ::nn;

#define CUDA_OK(call)                                               \
  do {                                                              \
    cudaError_t _e = (call);                                        \
    if (_e != cudaSuccess) {                                        \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(_e));                              \
      std::abort();                                                 \
    }                                                               \
  } while (0)

class TrtEngineImpl : public TrtEngine {
 public:
  TrtEngineImpl(std::string path, int batch_size, int version, bool dynamic);
  ~TrtEngineImpl();

  Engine::Kind kind() override { return Engine::Kind::kTrt; }
  std::string path() override { return path_; }
  void LoadBatch(int batch_id, const GoFeatures& features) override;
  void RunInference(int batch_size) override;
  void GetBatch(int batch_id, NNInferResult& result) override;
  void GetOwnership(int batch_id,
                    std::array<float, constants::kNumBoardLocs>& own) override;

  // Static engines only: a dynamic engine's setInputShape would change the
  // context while a previous batch is still queued on the stream.
  bool SupportsPipelining() override { return !dynamic_; }
  void WaitInputsConsumed() override {
    CUDA_OK(cudaEventSynchronize(inputs_consumed_));
  }
  void LaunchInference(int batch_size) override;
  void LaunchOutputCopy() override;
  void WaitOutputs() override { CUDA_OK(cudaEventSynchronize(outputs_ready_)); }

 private:
  struct BufferHandle {
    size_t size;  // bytes, at the full batch size
    nv::Dims dims;
    void* host_buf;
    void* device_buf;
    bool batched;  // leading dim is the (dynamic) batch dim
  };

  // Bytes of the first `n` rows (the whole buffer if it has no batch dim).
  size_t NumBytes(const BufferHandle& b, int n) const {
    return b.batched ? b.size / batch_size_ * n : b.size;
  }

  std::unordered_map<std::string, BufferHandle> buf_map_;
  std::unique_ptr<nv::IRuntime> runtime_;
  std::unique_ptr<nv::ICudaEngine> engine_;
  std::unique_ptr<nv::IExecutionContext> exec_context_;
  cudaStream_t stream_;

  std::vector<float> scores_;
  const int batch_size_;
  // Dynamic mode: RunInference(n) runs n rows (setInputShape per call, copies
  // n rows each way, no CUDA graph). Static mode runs all batch_size_ rows.
  const bool dynamic_;
  int cur_batch_size_;  // batch dim currently set on the context
  // LaunchInference was called and its LaunchOutputCopy not yet.
  bool output_copy_pending_ = false;
  const std::string path_;
  const int version_;

  const std::array<int, 4> planes_shape_;
  const std::array<int, 2> feats_shape_;
  const std::array<int, 2> pi_shape_;
  const std::array<int, 2> outcome_shape_;
  const std::array<int, 2> score_shape_;
  const std::array<int, 2> mcts_dist_shape_;

  // CUDA Graph Stuff
  void TryCaptureGraph();  // assumes one warmup enqueueV3 has already been run
  void DestroyGraph();

  bool cuda_graph_initialized_ = false;
  bool should_retry_capture_ = false;
  cudaGraph_t cuda_graph_{};
  cudaGraphExec_t cuda_graph_exec_{};

  // Pipelined use: recorded after a batch's input copies / output copies.
  cudaEvent_t inputs_consumed_{};
  cudaEvent_t outputs_ready_{};
};

TrtEngineImpl::TrtEngineImpl(std::string path, int batch_size, int version,
                             bool dynamic)
    : batch_size_(batch_size),
      dynamic_(dynamic),
      cur_batch_size_(batch_size),
      path_(path),
      version_(version),
      planes_shape_{batch_size_, BOARD_LEN, BOARD_LEN,
                    version_ == 0 ? constants::kNumInputFeaturePlanesV0
                                  : constants::kNumInputFeaturePlanesV1},
      feats_shape_{batch_size_, version_ == 0
                                    ? constants::kNumInputFeatureScalarsV0
                                    : constants::kNumInputFeatureScalarsV1},
      pi_shape_{batch_size_, constants::kMaxMovesPerPosition},
      outcome_shape_{batch_size_, constants::kNumValueLogits},
      score_shape_{batch_size_, constants::kNumScoreLogits},
      mcts_dist_shape_{batch_size_, constants::kNumVBuckets} {
  // Read back from file.
  std::string engine_data;
  FILE* const fp = fopen(path.c_str(), "r");
  while (!feof(fp)) {
    char buf[4096];
    size_t num_read = fread(buf, 1, 4096, fp);
    engine_data.append(std::string(buf, num_read));
  }
  fclose(fp);

  runtime_ =
      std::unique_ptr<nv::IRuntime>(nv::createInferRuntime(nn::trt::logger()));
  engine_ = std::unique_ptr<nv::ICudaEngine>(runtime_->deserializeCudaEngine(
      engine_data.c_str(), engine_data.length()));
  exec_context_ =
      std::unique_ptr<nv::IExecutionContext>(engine_->createExecutionContext());

  // Create stream.
  cudaStreamCreate(&stream_);
  CUDA_OK(cudaEventCreateWithFlags(&inputs_consumed_, cudaEventDisableTiming));
  CUDA_OK(cudaEventCreateWithFlags(&outputs_ready_, cudaEventDisableTiming));
  for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
    const char* name = engine_->getIOTensorName(i);
    nv::Dims dims = engine_->getTensorShape(name);

    CHECK(dims.nbDims > 0);
    const bool batched = dims.d[0] == -1;
    if (batched) dims.d[0] = batch_size_;
    size_t num_elems = std::accumulate(&dims.d[0], &dims.d[dims.nbDims], 1,
                                       std::multiplies<size_t>());
    size_t num_bytes = num_elems * sizeof(float);

    BufferHandle buf_handle;
    buf_handle.size = num_bytes;
    buf_handle.dims = dims;
    buf_handle.batched = batched;
    CUDA_OK(cudaMallocHost(&buf_handle.host_buf, num_bytes));
    CUDA_OK(cudaMalloc(&buf_handle.device_buf, num_bytes));
    exec_context_->setTensorAddress(name, buf_handle.device_buf);

    buf_map_[name] = buf_handle;
  }

  // Need to do this first according to API.
  exec_context_->setOptimizationProfileAsync(0, stream_);
  cudaStreamSynchronize(stream_);

  // Configure inputs for execution context.
  BufferHandle input_planes = buf_map_[nn::trt::input::kPlanesName];
  BufferHandle input_features = buf_map_[nn::trt::input::kFeaturesName];
  exec_context_->setInputShape(nn::trt::input::kPlanesName, input_planes.dims);
  exec_context_->setInputShape(nn::trt::input::kFeaturesName,
                               input_features.dims);

  if (version_ == 0) {
    // Set scores as constant.
    for (int i = 0; i < constants::kNumScoreLogits; ++i) {
      float score =
          0.05f *
          (static_cast<float>(i - constants::kScoreInflectionPoint) + 0.5f);
      static_cast<float*>(buf_map_[nn::trt::input::kScoresName].host_buf)[i] =
          score;
    }
    BufferHandle input_scores = buf_map_[nn::trt::input::kScoresName];
    exec_context_->setInputShape(nn::trt::input::kScoresName,
                                 input_scores.dims);
  }

  if (dynamic_) {
    for (const char* name :
         {nn::trt::input::kPlanesName, nn::trt::input::kFeaturesName}) {
      CHECK(buf_map_[name].batched)
          << "dynamic TRT engine needs a dynamic batch dim on input `" << name
          << "` (engine built with static shapes?): " << path_;
      const nv::Dims max_dims =
          engine_->getProfileShape(name, 0, nv::OptProfileSelector::kMAX);
      CHECK(batch_size_ <= max_dims.d[0])
          << "batch size " << batch_size_ << " exceeds the engine profile max "
          << max_dims.d[0] << " for `" << name << "`: " << path_;
    }
  }

  // Warmup run before capture.
  CHECK(exec_context_->enqueueV3(stream_));
  cudaStreamSynchronize(stream_);
  if (dynamic_) {
    LOG(INFO) << "Dynamic-batch TRT engine (max batch " << batch_size_
              << "), CUDA graphs off.";
  } else {
    TryCaptureGraph();
  }
}

TrtEngineImpl::~TrtEngineImpl() {
  for (auto& [name, buf_handle] : buf_map_) {
    cudaFreeHost(buf_handle.host_buf);
    cudaFree(buf_handle.device_buf);
  }

  DestroyGraph();
  cudaEventDestroy(inputs_consumed_);
  cudaEventDestroy(outputs_ready_);
}

void TrtEngineImpl::DestroyGraph() {
  if (cuda_graph_initialized_) {
    cudaGraphExecDestroy(cuda_graph_exec_);
    cudaGraphDestroy(cuda_graph_);
    cuda_graph_initialized_ = false;
  }
}

void TrtEngineImpl::TryCaptureGraph() {
  const char* env = std::getenv("TRT_CUDA_GRAPH");
  if (env != nullptr) {
    std::string val(env);
    if (val == "0" || val == "false" || val == "no" || val == "off") {
      LOG(INFO) << "CUDA Graph Capture disabled via TRT_CUDA_GRAPH=" << val;
      return;
    }
  }
  LOG(INFO) << "Attempting CUDA Graph Capture for TRT Engine.";
  if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal) !=
      cudaSuccess) {
    LOG(WARNING) << "CUDA Graph Capture Failed: could not begin capture.";
    return;
  }

  CHECK(exec_context_->enqueueV3(stream_));

  if (cudaStreamEndCapture(stream_, &cuda_graph_) != cudaSuccess) {
    auto err = cudaGetLastError();
    LOG(WARNING) << "CUDA Graph Capture Failed: " << cudaGetErrorName(err)
                 << ", " << cudaGetErrorString(err);
    return;
  }

  if (cudaGraphInstantiate(&cuda_graph_exec_, cuda_graph_, 0) != cudaSuccess) {
    auto err = cudaGetLastError();
    LOG(WARNING) << "CUDA Graph Instantiation Failed: " << cudaGetErrorName(err)
                 << ", " << cudaGetErrorString(err);
    cudaGraphDestroy(cuda_graph_);
    return;
  }

  cuda_graph_initialized_ = true;
  LOG(INFO) << "CUDA Graph Capture Succeeded for TRT Engine.";
}

void TrtEngineImpl::LoadBatch(int batch_id, const GoFeatures& features) {
  float* planes_buf =
      static_cast<float*>(buf_map_[nn::trt::input::kPlanesName].host_buf);
  float* feats_buf =
      static_cast<float*>(buf_map_[nn::trt::input::kFeaturesName].host_buf);
  int planes_slice_size = SliceSize(planes_shape_, 1);
  int feats_slice_size = SliceSize(feats_shape_, 1);

  std::fill(planes_buf + batch_id * planes_slice_size,
            planes_buf + (batch_id + 1) * planes_slice_size, 0);
  std::fill(feats_buf + batch_id * feats_slice_size,
            feats_buf + (batch_id + 1) * feats_slice_size, 0);
  LoadGoFeatures(planes_buf, feats_buf, planes_shape_, feats_shape_, features,
                 batch_id, version_);
}

void TrtEngineImpl::RunInference(int batch_size) {
  LaunchInference(batch_size);
  LaunchOutputCopy();
  cudaStreamSynchronize(stream_);

  if (should_retry_capture_) {
    should_retry_capture_ = false;
    TryCaptureGraph();
  }
}

// Enqueues the input copies and the compute. Does not wait. A failed graph
// launch falls back to enqueueV3; the graph is re-captured only by
// RunInference (capture needs an idle stream).
void TrtEngineImpl::LaunchInference(int batch_size) {
  CHECK(!output_copy_pending_)
      << "LaunchInference called again before LaunchOutputCopy";
  output_copy_pending_ = true;
  const int n = dynamic_ ? batch_size : batch_size_;
  CHECK(n >= 1 && n <= batch_size_)
      << "RunInference batch " << n << " not in [1, " << batch_size_ << "]";
  if (n != cur_batch_size_) {
    for (const char* name :
         {nn::trt::input::kPlanesName, nn::trt::input::kFeaturesName,
          nn::trt::input::kScoresName}) {
      auto it = buf_map_.find(name);
      if (it == buf_map_.end() || !it->second.batched) continue;
      nv::Dims dims = it->second.dims;
      dims.d[0] = n;
      CHECK(exec_context_->setInputShape(name, dims));
    }
    cur_batch_size_ = n;
  }

  // Inputs.
  BufferHandle input_planes = buf_map_[nn::trt::input::kPlanesName];
  BufferHandle input_features = buf_map_[nn::trt::input::kFeaturesName];
  BufferHandle input_scores = buf_map_[nn::trt::input::kScoresName];

  cudaMemcpyAsync(input_planes.device_buf, input_planes.host_buf,
                  NumBytes(input_planes, n), cudaMemcpyHostToDevice, stream_);
  cudaMemcpyAsync(input_features.device_buf, input_features.host_buf,
                  NumBytes(input_features, n), cudaMemcpyHostToDevice, stream_);
  cudaMemcpyAsync(input_scores.device_buf, input_scores.host_buf,
                  NumBytes(input_scores, n), cudaMemcpyHostToDevice, stream_);
  CUDA_OK(cudaEventRecord(inputs_consumed_, stream_));
  if (cuda_graph_initialized_) {
    auto err = cudaGraphLaunch(cuda_graph_exec_, stream_);
    if (err != cudaSuccess) {
      cudaGetLastError();  // clear error state
      DestroyGraph();
      // cudaErrorIllegalAddress is a sticky context error: the entire CUDA
      // context is poisoned and enqueueV3 will fail too. Recovery requires
      // cudaDeviceReset() + full engine reload, but that also frees the pinned
      // batch buffers so LoadBatch() would need to re-run — not possible here.
      // TODO: make RunInference() return bool and retry at NNInterface level.
      LOG_IF(FATAL, err == cudaErrorIllegalAddress)
          << "CUDA context poisoned (" << cudaGetErrorName(err)
          << "); engine reload requires interface change to recover.";
      LOG(WARNING) << "CUDA Graph Launch Failed (" << cudaGetErrorName(err)
                   << "), falling back to enqueueV3";
      should_retry_capture_ = true;
      CHECK(exec_context_->enqueueV3(stream_));
    }
  } else {
    CHECK(exec_context_->enqueueV3(stream_));
  }
}

// Enqueues the output copies of the batch last passed to LaunchInference.
void TrtEngineImpl::LaunchOutputCopy() {
  CHECK(output_copy_pending_) << "LaunchOutputCopy without LaunchInference";
  output_copy_pending_ = false;
  const int n = cur_batch_size_;
  BufferHandle output_pi_logits = buf_map_[nn::trt::output::kPiLogitsName];
  BufferHandle output_pi_probs = buf_map_[nn::trt::output::kPiProbsName];
  BufferHandle output_outcome = buf_map_[nn::trt::output::kOutcomeName];
  BufferHandle output_own = buf_map_[nn::trt::output::kOwnershipName];
  BufferHandle output_score = buf_map_[nn::trt::output::kScoreName];
  BufferHandle output_opt_logits = buf_map_[nn::trt::output::kOptPiLogitsName];
  BufferHandle output_err2_outcome =
      buf_map_[nn::trt::output::kErrSquaredOutcome];
  BufferHandle output_mcts_dist = buf_map_[nn::trt::output::kMctsDistName];

  cudaMemcpyAsync(output_pi_logits.host_buf, output_pi_logits.device_buf,
                  NumBytes(output_pi_logits, n), cudaMemcpyDeviceToHost,
                  stream_);
  cudaMemcpyAsync(output_pi_probs.host_buf, output_pi_probs.device_buf,
                  NumBytes(output_pi_probs, n), cudaMemcpyDeviceToHost,
                  stream_);
  cudaMemcpyAsync(output_outcome.host_buf, output_outcome.device_buf,
                  NumBytes(output_outcome, n), cudaMemcpyDeviceToHost, stream_);
  cudaMemcpyAsync(output_own.host_buf, output_own.device_buf,
                  NumBytes(output_own, n), cudaMemcpyDeviceToHost, stream_);
  cudaMemcpyAsync(output_score.host_buf, output_score.device_buf,
                  NumBytes(output_score, n), cudaMemcpyDeviceToHost, stream_);
  if (version_ != 0) {
    cudaMemcpyAsync(output_opt_logits.host_buf, output_opt_logits.device_buf,
                    NumBytes(output_opt_logits, n), cudaMemcpyDeviceToHost,
                    stream_);
    cudaMemcpyAsync(
        output_err2_outcome.host_buf, output_err2_outcome.device_buf,
        NumBytes(output_err2_outcome, n), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(output_mcts_dist.host_buf, output_mcts_dist.device_buf,
                    NumBytes(output_mcts_dist, n), cudaMemcpyDeviceToHost,
                    stream_);
  }
  CUDA_OK(cudaEventRecord(outputs_ready_, stream_));
}

void TrtEngineImpl::GetBatch(int batch_id, NNInferResult& result) {
  float* pi_logits_buf =
      static_cast<float*>(buf_map_[nn::trt::output::kPiLogitsName].host_buf);
  float* pi_probs_buf =
      static_cast<float*>(buf_map_[nn::trt::output::kPiProbsName].host_buf);
  float* outcome_buf =
      static_cast<float*>(buf_map_[nn::trt::output::kOutcomeName].host_buf);
  float* score_buf =
      static_cast<float*>(buf_map_[nn::trt::output::kScoreName].host_buf);
  float* err2_buf = static_cast<float*>(
      buf_map_[nn::trt::output::kErrSquaredOutcome].host_buf);
  float* mcts_dist_buf =
      static_cast<float*>(buf_map_[nn::trt::output::kMctsDistName].host_buf);

  const int pi_slice_size = SliceSize(pi_shape_, 1);
  const int outcome_slice_size = SliceSize(outcome_shape_, 1);
  const int score_slice_size = SliceSize(score_shape_, 1);

  // std::copy doesn't work here.
  float* pi_logits = pi_logits_buf + pi_slice_size * batch_id;
  for (int i = 0; i < constants::kMaxMovesPerPosition; ++i) {
    result.move_logits[i] = pi_logits[i];
  }
  float* pi_probs = pi_probs_buf + pi_slice_size * batch_id;
  for (int i = 0; i < constants::kMaxMovesPerPosition; ++i) {
    result.move_probs[i] = pi_probs[i];
  }
  float* outcome = outcome_buf + outcome_slice_size * batch_id;
  for (int i = 0; i < constants::kNumValueLogits; ++i) {
    result.value_probs[i] = outcome[i];
  }
  float* score = score_buf + score_slice_size * batch_id;
  for (int i = 0; i < constants::kNumScoreLogits; ++i) {
    result.score_probs[i] = score[i];
  }

  if (version_ != 0) {
    // Optimistic Policy
    float* opt_logits_buf = static_cast<float*>(
        buf_map_[nn::trt::output::kOptPiLogitsName].host_buf);
    const int opt_slice_size =
        static_cast<int>(buf_map_[nn::trt::output::kOptPiLogitsName].size /
                         sizeof(float) / batch_size_);
    float* opt_logits = opt_logits_buf + opt_slice_size * batch_id;
    core::Softmax<constants::kMaxMovesPerPosition>(
        opt_logits, result.opt_move_probs.data());

    // Squared Error
    result.err2_outcome = err2_buf[batch_id];

    // Value Distribution
    const int mcts_dist_slice_size = SliceSize(mcts_dist_shape_, 1);
    float* mcts_dist = mcts_dist_buf + mcts_dist_slice_size * batch_id;
    for (int i = 0; i < constants::kNumVBuckets; ++i) {
      result.mcts_value_dist[i] = mcts_dist[i];
    }
  }
}

void TrtEngineImpl::GetOwnership(
    int batch_id, std::array<float, constants::kNumBoardLocs>& own) {
  // "04:own" is (N, 19, 19) tanh, copied to host in RunInference.
  float* own_buf =
      static_cast<float*>(buf_map_[nn::trt::output::kOwnershipName].host_buf);
  float* own_row = own_buf + constants::kNumBoardLocs * batch_id;
  for (int i = 0; i < constants::kNumBoardLocs; ++i) {
    own[i] = own_row[i];
  }
}

}  // namespace

/* static */ std::unique_ptr<TrtEngine> TrtEngine::Create(std::string path,
                                                          int batch_size,
                                                          int version,
                                                          bool dynamic) {
  return std::make_unique<TrtEngineImpl>(path, batch_size, version, dynamic);
}

}  // namespace nn
