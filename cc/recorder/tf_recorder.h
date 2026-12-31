#ifndef RECORDER_TF_RECORDER_H_
#define RECORDER_TF_RECORDER_H_

#include <memory>
#include <string>

#include "cc/game/game.h"
#include "cc/recorder/move_search_stats.h"

namespace recorder {

// How a trainable move's frequency weight (number of copies written) is set.
//  kLegacy: 0.5 + 0.5 * kld / game-mean kld.
//  kBanded: trainable moves in a flush are split into kSurpriseGroups
//    equal-count groups by |root_q_outcome|; r = kld / group-mean kld (removes
//    the KL drop as values approach +-1). Per game,
//    w = 0.5 + 0.5 r^a / game-mean(r^a), with a in [0, 1] the largest
//    exponent keeping the game's effective sample size (sum w)^2 / (n sum w^2)
//    >= kSurpriseMinEss (0.85); a = 1 when already above. Capped at
//    kSurpriseMaxWeight.
enum class SurpriseWeighting { kLegacy, kBanded };

/*
 * Class responsible for recording games to TF examples.
 *
 * This class is not thread safe.
 */
class TfRecorder {
 public:
  virtual ~TfRecorder() = default;

  // Disable Copy and Move.
  TfRecorder(TfRecorder const&) = delete;
  TfRecorder& operator=(TfRecorder const&) = delete;
  TfRecorder(TfRecorder&&) = delete;
  TfRecorder& operator=(TfRecorder&&) = delete;

  // Recorder Impl.
  virtual void RecordGame(int thread_id, const game::Board& init_board,
                          const game::Game& game,
                          const std::vector<MoveSearchRecord>& move_infos) = 0;

  // Flushes all pending writes. Not thread safe.
  virtual void Flush() = 0;

  // `write_stats`: also write a .stats and a .visit_count file per chunk.
  static std::unique_ptr<TfRecorder> Create(
      std::string path, int num_threads, int gen, std::string worker_id,
      SurpriseWeighting surprise_weighting = SurpriseWeighting::kLegacy,
      bool write_stats = false);

 protected:
  TfRecorder() = default;
};
}  // namespace recorder

#endif
