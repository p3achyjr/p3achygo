#ifndef NN_ENGINE_ENGINE_H_
#define NN_ENGINE_ENGINE_H_

#include <memory>

#include "cc/constants/constants.h"
#include "cc/core/vmath.h"
#include "cc/nn/engine/go_features.h"

namespace nn {

struct NNInferResult {
  std::array<float, constants::kMaxMovesPerPosition> move_logits;
  std::array<float, constants::kMaxMovesPerPosition> move_probs;
  std::array<float, constants::kNumValueLogits> value_probs;
  std::array<float, constants::kNumScoreLogits> score_probs;
  alignas(MM_ALIGN)
      std::array<float, constants::kMaxMovesPerPosition> opt_move_probs;
  float err2_outcome;
  std::array<float, constants::kNumVBuckets> mcts_value_dist;
};

class Engine {
 public:
  enum class Kind : uint8_t {
    kUnknown = 0,
    kTrt = 1,
    kTF = 2,
    kTFTrt = 3,
    kTFXla = 4,
  };

  virtual ~Engine() = default;
  virtual Kind kind() = 0;
  virtual std::string path() = 0;
  virtual void LoadBatch(int batch_id, const GoFeatures& features) = 0;
  // Runs the first `batch_size` rows (1 <= batch_size <= the engine's batch
  // size). Fixed-batch engines ignore it and run every row.
  virtual void RunInference(int batch_size) = 0;
  virtual void GetBatch(int batch_id, NNInferResult& result) = 0;
  virtual void GetOwnership(
      int batch_id, std::array<float, constants::kNumBoardLocs>& own) = 0;

  // Pipelined use: RunInference split into steps that do not wait for the
  // GPU, so the host can load the next batch while the current one runs.
  // Per batch: WaitInputsConsumed() (the previous batch's input copy is done,
  // so the host input buffer may be overwritten) -> LoadBatch rows ->
  // LaunchInference(n) -> read the previous batch's outputs ->
  // LaunchOutputCopy() -> later WaitOutputs() -> GetBatch rows.
  // All steps go on one stream, so the GPU runs them in the order called.
  // Each LaunchInference must be followed by its LaunchOutputCopy before the
  // next LaunchInference.
  virtual bool SupportsPipelining() { return false; }
  virtual void WaitInputsConsumed() {}
  virtual void LaunchInference(int batch_size) {}
  virtual void LaunchOutputCopy() {}
  virtual void WaitOutputs() {}

 protected:
  Engine() = default;
};

inline std::string KindToString(Engine::Kind kind) {
  if (kind == Engine::Kind::kTrt) {
    return "TensorRT";
  } else if (kind == Engine::Kind::kTF) {
    return "TF";
  } else if (kind == Engine::Kind::kTFTrt) {
    return "TF-TRT";
  } else if (kind == Engine::Kind::kTFXla) {
    return "TF-XLA";
  }

  return "??";
}
}  // namespace nn

#endif
