#ifndef RECORDER_GAME_RECORDER_H_
#define RECORDER_GAME_RECORDER_H_

#include <string>

#include "cc/game/game.h"
#include "cc/mcts/tree.h"
#include "cc/recorder/move_search_stats.h"
#include "cc/recorder/sgf_recorder.h"
#include "cc/recorder/tf_recorder.h"

namespace recorder {

/*
 * Class responsible for recording games to training examples and SGFs.
 *
 * Does not do any actual recording--proxies to `TfRecorder` and `SgfRecorder`.
 */
class GameRecorder {
 public:
  virtual ~GameRecorder() = default;

  // Disable Copy and Move.
  GameRecorder(GameRecorder const&) = delete;
  GameRecorder& operator=(GameRecorder const&) = delete;
  GameRecorder(GameRecorder&&) = delete;
  GameRecorder& operator=(GameRecorder&&) = delete;

  // `start_note` (e.g. the self-play start kind) is written to the SGF as a
  // comment on the first move.
  virtual void RecordGame(int thread_id, const game::Board& init_board,
                          const game::Game& game,
                          const std::vector<MoveSearchRecord>& move_infos,
                          std::string start_note = "") = 0;

  virtual void RecordEvalGame(int thread_id, const game::Game& game,
                              const std::string& b_name,
                              const std::string& w_name) = 0;

  static std::unique_ptr<GameRecorder> Create(
      std::string path, int num_threads, int flush_interval, int gen,
      std::string worker_id,
      SurpriseWeighting surprise_weighting = SurpriseWeighting::kLegacy,
      bool write_stats = false);

 protected:
  GameRecorder() = default;
};
}  // namespace recorder

#endif
