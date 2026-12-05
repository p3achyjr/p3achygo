#ifndef NN_ENGINE_TRT_ENGINE_H_
#define NN_ENGINE_TRT_ENGINE_H_

#include <memory>

#include "cc/nn/engine/engine.h"

namespace nn {

/*
 * Wrapper around inference for TRT engines converted from a .onnx model.
 */
class TrtEngine : public Engine {
 public:
  virtual ~TrtEngine() = default;

  virtual Engine::Kind kind() override = 0;
  virtual std::string path() override = 0;
  virtual void LoadBatch(int batch_id, const GoFeatures& features) override = 0;
  virtual void RunInference(int batch_size) override = 0;
  virtual void GetBatch(int batch_id, NNInferResult& result) override = 0;
  virtual void GetOwnership(
      int batch_id,
      std::array<float, constants::kNumBoardLocs>& own) override = 0;

  // `dynamic`: run RunInference(n)'s n rows only (needs an engine built with a
  // dynamic batch dim, max >= batch_size; no CUDA graphs). Otherwise every call
  // runs all batch_size rows and may use a CUDA graph.
  static std::unique_ptr<TrtEngine> Create(std::string path, int batch_size,
                                           int version, bool dynamic = false);

 protected:
  TrtEngine() = default;
};

}  // namespace nn

#endif
