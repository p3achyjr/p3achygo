// 2026-11-27 (user: hunt for better signals of regret gain, label g = R(400) -
// R(400->800 continued), cost: free + a few NN evals). Same seed tree / Gumbel
// seed as reuse_grid_study base 400 (so pi400 and c800 reproduce it
// bit-identically), then dumps candidate signals: raw final child stats (16 x
// 11), sequential-halving round log (via mcts::g_halving_log), tree-walk stats,
// board tactics, and NN evals done AFTER both searches (root under 8
// symmetries, top-2 children (by N after 400) under 8 symmetries, root
// ownership). Outputs rows.tsv, pols.f32 (2 x 362: pi400, c800), raw.f32 (kRaw
// floats).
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
#include "cc/game/symmetry.h"
#include "cc/mcts/bias_cache.h"
#include "cc/mcts/gumbel.h"
#include "cc/mcts/node_table.h"
#include "cc/mcts/tree.h"
#include "cc/nn/engine/engine_factory.h"
#include "cc/nn/nn_interface.h"
#include "cc/proto/feature_util.h"
#include "example.pb.h"

ABSL_FLAG(std::string, model_path, "", "TRT engine.");
ABSL_FLAG(std::string, chunk_path, "", "Golden chunk (.tfrecord.zz).");
ABSL_FLAG(std::string, out_dir, "", "Output directory.");
ABSL_FLAG(int, num_examples, 1000, "First N records of the chunk.");
ABSL_FLAG(int, num_threads, 16, "Worker threads (= engine batch).");
ABSL_FLAG(int, arm_k, 16, "Arm k.");
ABSL_FLAG(uint64_t, run_seed, 20261125, "Base RNG seed.");
ABSL_FLAG(std::string, size_file, "",
          "Seed tree sizes to draw from, one per line.");
ABSL_FLAG(int, salt, 0, "Per-chunk salt for the size draw and seed-tree RNG.");
ABSL_FLAG(bool, size_by_idx, false,
          "Seed size = size_file line idx (one per record) instead of a draw.");

namespace {

using ::game::AsLoc;
using ::game::Color;
using ::game::Game;
using ::mcts::TreeNode;
using ::tensorflow::Example;
using ::tensorflow::GetFeatureValues;
using Arr = std::array<float, constants::kMaxMovesPerPosition>;
using ::nn::NNInferResult;

constexpr int64_t kTimeoutUs = 400;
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

constexpr float kSmallLogitX =
    -1e6f;                   // only used to zero illegal moves after softmax
constexpr int kVisitX = 50;  // = gumbel.cc kVisit
constexpr float kValueScaleX = 1.0f;  // = gumbel.cc kValueScale

float VMixedX(const TreeNode* node) {  // copy of gumbel.cc VMixed
  double wq = 0, vp = 0, vn = 0;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    const float n_a = mcts::NAction(node, a);
    if (n_a > 0) {
      wq += node->move_probs[a] * mcts::Q(node, a);
      vp += node->move_probs[a];
      vn += n_a;
    }
  }
  if (vn == 0) return node->init_util_est;
  return (wq * vn / vp + node->init_util_est) / (1 + vn);
}

int WinnerVisits(int n, int k) {  // = SearchRoot theoretical_winner_visits
  int rounds = std::max(static_cast<int>(std::log2(k)), 1), w = 0;
  for (int kt = k; kt > 1; kt /= 2)
    w += std::round(float(n) / float(rounds * kt));
  return w;
}

Arr ImprovedUnion(TreeNode* root, const Game& game, Color color, float max_n) {
  auto q_norm = [](float q) { return (q + 1.1f) / 2.2f; };
  const float v_mix = q_norm(VMixedX(root));
  Arr logits;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    if (!game.IsValidMove(a, color)) {
      logits[a] = kSmallLogitX;
      continue;
    }
    const float q =
        mcts::NAction(root, a) > 0 ? q_norm(mcts::Q(root, a)) : v_mix;
    logits[a] = root->move_logits[a] + (kVisitX + max_n) * kValueScaleX * q;
  }
  float mx = *std::max_element(logits.begin(), logits.end());
  double s = 0;
  Arr out;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    out[a] = std::exp(logits[a] - mx);
    s += out[a];
  }
  for (auto& x : out) x /= s;
  return out;
}

mcts::GumbelSearchParams Params(int n, int k) {
  return mcts::GumbelSearchParams::Builder()
      .set_n(n)
      .set_k(k)
      .set_noise_scaling(1.0f)
      .set_nonroot_var_scale_prior_visits(-1)
      .build();
}

std::pair<int, uint64_t> Fingerprint(const TreeNode* root) {
  uint64_t h = Mix(root->n);
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a)
    h = Mix(h ^ (static_cast<uint64_t>(root->child_visits[a]) << 9 | a));
  return {root->n, h};
}

struct Seeded {
  Game game;
  std::unique_ptr<mcts::MctsNodeTable> table;
  TreeNode* root;
  int seed_n;
  uint64_t fp;
};

Seeded MakeSeeded(mcts::GumbelEvaluator& ev, const Position& p, int s,
                  uint64_t seed_seed) {
  Seeded r{MakeGame(p), std::make_unique<mcts::MctsNodeTable>(), nullptr, 0, 0};
  r.root = r.table->GetOrCreate(r.game.board().hash(), p.color, false);
  if (s > 0) {
    core::Probability sp(seed_seed);
    ev.SearchRootPuct(sp, r.game, r.table.get(), r.root, p.color, s,
                      mcts::PuctParams::Builder()
                          .set_kind(mcts::PuctRootSelectionPolicy::kLcb)
                          .build());
  }
  std::tie(r.seed_n, r.fp) = Fingerprint(r.root);
  return r;
}

struct Sig {
  float root_err, root_nn_q, root_q, root_var, c1_q, c2_q, c1_var, c2_var,
      c1_err, c2_err, lcb1_minus_ucb2;
  int c1_n, c2_n;
};

Sig Signals(TreeNode* root) {  // = miss_signals RunSearch signals
  Sig o;
  Arr n, q;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    n[a] = mcts::NAction(root, a);
    q[a] = n[a] > 0 ? mcts::QOutcome(root, a)
                    : std::numeric_limits<float>::quiet_NaN();
  }
  o.root_err = root->init_err_est;
  o.root_nn_q = root->init_outcome_est;
  o.root_q = mcts::VOutcome(root);
  o.root_var = root->v_outcome_var;
  int a1 = -1, a2 = -1;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    if (n[a] <= 0) continue;
    if (a1 < 0 || n[a] > n[a1]) {
      a2 = a1;
      a1 = a;
    } else if (a2 < 0 || n[a] > n[a2]) {
      a2 = a;
    }
  }
  auto cvar = [&](int a) {
    const TreeNode* c = root->children[a];
    return c == nullptr ? 0.0f : static_cast<float>(c->v_outcome_var);
  };
  auto cerr = [&](int a) {
    const TreeNode* c = root->children[a];
    return c == nullptr ? 0.0f : c->init_err_est;
  };
  o.c1_n = a1 < 0 ? 0 : n[a1];
  o.c2_n = a2 < 0 ? 0 : n[a2];
  o.c1_q = a1 < 0 ? 0 : q[a1];
  o.c2_q = a2 < 0 ? 0 : q[a2];
  o.c1_var = a1 < 0 ? 0 : cvar(a1);
  o.c2_var = a2 < 0 ? 0 : cvar(a2);
  o.c1_err = a1 < 0 ? 0 : cerr(a1);
  o.c2_err = a2 < 0 ? 0 : cerr(a2);
  o.lcb1_minus_ucb2 = (a1 < 0 || a2 < 0) ? 0
                                         : mcts::Lcb(root, a1, 0.05f) -
                                               mcts::Ucb(root, a2, 0.05f);
  return o;
}

constexpr int kCs = 16 * 11, kHl = 30 * 5, kSymR = 8 * 6, kSymC = 2 * 8 * 3;
constexpr int kRaw = kCs + kHl + kSymR + kSymC;
constexpr char kHeader[] =
    "idx\ts\tseed_n\tspent400\tspentc800\tn_pre\troot_score\troot_score_"
    "nn\troot_score_var\troot_util_nn\troot_v\tn_children_visited"
    "\tpv_depth\tb1_n\tb1_var\tb1_reply_top_share\tb1_reply_qgap\tb1_reply_"
    "entropy\tb1_nreplies\tb2_n\tb2_var\tb2_reply_top_share"
    "\tb2_reply_qgap\tb2_reply_entropy\tb2_nreplies\town_lt05\town_lt08\town_"
    "absmean\tmy_atari\top_atari\tmy_lib2\top_lib2"
    "\tladdered\tko\tstones\n";

struct ChildSum {
  float n = 0, var = 0, top_share = 0, qgap = 0, entropy = 0, nrep = 0;
};

ChildSum Summ(const TreeNode* c) {
  ChildSum o;
  if (c == nullptr) return o;
  o.n = c->n;
  o.var = c->v_outcome_var;
  float tot = 0, n1 = 0, n2 = 0;
  int a1 = -1, a2 = -1;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    const float x = mcts::NAction(c, a);
    if (x <= 0) continue;
    tot += x;
    o.nrep += 1;
    if (x > n1) {
      n2 = n1;
      a2 = a1;
      n1 = x;
      a1 = a;
    } else if (x > n2) {
      n2 = x;
      a2 = a;
    }
  }
  if (tot <= 0) return o;
  o.top_share = n1 / tot;
  o.qgap = a2 < 0 ? 0 : mcts::QOutcome(c, a1) - mcts::QOutcome(c, a2);
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    const float x = mcts::NAction(c, a);
    if (x > 0) o.entropy -= (x / tot) * std::log(x / tot);
  }
  return o;
}

int PvDepth(const TreeNode* node) {
  int d = 0;
  while (node != nullptr && d < 200) {
    int best = -1;
    float bn = 0;
    for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
      const float x = mcts::NAction(node, a);
      if (x > bn) {
        bn = x;
        best = a;
      }
    }
    if (best < 0) break;
    node = node->children[best];
    ++d;
  }
  return d;
}

void Worker(nn::NNInterface* nn, int tid, int num_threads,
            const std::vector<Position>* positions,
            const std::vector<int>* sizes, std::FILE* tsv, std::FILE* pols,
            std::FILE* raw, absl::Mutex* mu) {
  nn->RegisterThread(tid);
  const uint64_t run_seed = absl::GetFlag(FLAGS_run_seed);
  const uint64_t salted =
      run_seed ^
      Mix(0x5a17ULL + static_cast<uint64_t>(absl::GetFlag(FLAGS_salt)));
  const int k = absl::GetFlag(FLAGS_arm_k);
  const bool by_idx = absl::GetFlag(FLAGS_size_by_idx);
  for (size_t j = tid; j < positions->size(); j += num_threads) {
    const Position& p = (*positions)[j];
    const int s = by_idx ? (*sizes)[p.idx]
                         : (*sizes)[SeedFor(salted, p.idx, 50) % sizes->size()];
    const uint64_t seed = SeedFor(run_seed, p.idx, 2);
    const uint64_t seed_seed = SeedFor(salted, p.idx, 100);
    std::vector<float> rawv(kRaw, std::numeric_limits<float>::quiet_NaN());
    mcts::BiasCache bias_cache(0.8f, 0.3f);
    mcts::GumbelEvaluator ev(nn, tid, &bias_cache);
    Seeded t = MakeSeeded(ev, p, s, seed_seed);
    TreeNode* root = t.root;
    const int n_pre = root->n;
    core::Probability prob(seed);
    std::vector<mcts::HalvingLogEntry> hlog;
    mcts::g_halving_log = &hlog;
    auto r1 = ev.SearchRoot(prob, t.game, t.table.get(), root, p.color,
                            Params(400, k));
    mcts::g_halving_log = nullptr;
    // raw child stats in final sequential-halving order
    for (size_t i = 0; i < r1.child_stats.size() && i < 16; ++i) {
      const auto& c = r1.child_stats[i];
      const float v[11] = {static_cast<float>(c.move),
                           static_cast<float>(c.n),
                           c.q,
                           c.qz,
                           c.score,
                           c.var,
                           c.prob,
                           c.logit,
                           c.gumbel_noise,
                           c.qtransform,
                           c.improved_policy};
      std::copy(v, v + 11, rawv.begin() + i * 11);
    }
    for (size_t i = 0; i < hlog.size() && i < 30; ++i) {
      const auto& h = hlog[i];
      const float v[5] = {static_cast<float>(h.round), static_cast<float>(h.a),
                          h.n, h.q, h.score};
      std::copy(v, v + 5, rawv.begin() + kCs + i * 5);
    }
    // tree-walk stats after 400 (before the continuation changes the tree)
    int a1 = -1, a2 = -1;
    float n1 = 0, n2 = 0, nvis = 0;
    for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
      const float x = mcts::NAction(root, a);
      if (x <= 0) continue;
      nvis += 1;
      if (x > n1) {
        n2 = n1;
        a2 = a1;
        n1 = x;
        a1 = a;
      } else if (x > n2) {
        n2 = x;
        a2 = a;
      }
    }
    const ChildSum b1 = Summ(a1 < 0 ? nullptr : root->children[a1].load());
    const ChildSum b2 = Summ(a2 < 0 ? nullptr : root->children[a2].load());
    const int pv = PvDepth(root);
    const std::string line_a = absl::StrFormat(
        "%d\t%d\t%d\t%d\t", p.idx, s, t.seed_n, static_cast<int>(r1.visits));
    const std::string line_b = absl::StrFormat(
        "\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.0f\t%d"
        "\t%.0f\t%.6f\t%.6f\t%.6f\t%.6f\t%.0f\t%.0f\t%.6f\t%.6f\t%.6f\t%.6f\t%."
        "0f",
        n_pre, root->score, root->init_score_est, root->init_score_var,
        root->init_util_est, mcts::V(root), nvis, pv, b1.n, b1.var,
        b1.top_share, b1.qgap, b1.entropy, b1.nrep, b2.n, b2.var, b2.top_share,
        b2.qgap, b2.entropy, b2.nrep);
    // continuation 400 -> 800 on the same tree, same RNG (= reuse_grid_study
    // c800 of base 400)
    auto r2 = ev.SearchRoot(prob, t.game, t.table.get(), root, p.color,
                            Params(400, k));
    const Arr c800 = ImprovedUnion(
        root, t.game, p.color,
        2 * std::log(static_cast<float>(WinnerVisits(800, k) + 1)));
    std::string line =
        line_a + absl::StrFormat("%d", static_cast<int>(r2.visits)) + line_b;
    // NN evals (after both searches; they do not touch the tree or the search
    // RNG)
    const int top = static_cast<int>(
        std::max_element(r1.pi_improved.begin(), r1.pi_improved.end()) -
        r1.pi_improved.begin());
    auto value = [](const NNInferResult& r) {
      return r.value_probs[1] - r.value_probs[0];
    };
    auto score = [](const NNInferResult& r) {
      float e = 0;
      for (int i = 0; i < constants::kNumScoreLogits; ++i)
        e += r.score_probs[i] * (i - constants::kScoreInflectionPoint + .5f);
      return e;
    };
    Arr pid{};
    for (int sy = 0; sy < 8; ++sy) {
      const NNInferResult r = nn->LoadAndGetInferenceSym(
          tid, t.game, p.color, static_cast<game::Symmetry>(sy));
      if (sy == 0) pid = r.move_probs;
      float tv = 0;
      for (int a = 0; a < constants::kMaxMovesPerPosition; ++a)
        tv += std::abs(r.move_probs[a] - pid[a]);
      const int am = static_cast<int>(
          std::max_element(r.move_probs.begin(), r.move_probs.end()) -
          r.move_probs.begin());
      const float v[6] = {value(r),
                          score(r),
                          std::sqrt(r.err2_outcome),
                          0.5f * tv,
                          static_cast<float>(am),
                          r.move_probs[top]};
      std::copy(v, v + 6, rawv.begin() + kCs + kHl + sy * 6);
    }
    for (int ci = 0; ci < 2; ++ci) {
      const int a = ci == 0 ? a1 : a2;
      if (a < 0) continue;
      Game g = t.game;
      g.PlayMove(AsLoc(a), p.color);
      for (int sy = 0; sy < 8; ++sy) {
        const NNInferResult r =
            nn->LoadAndGetInferenceSym(tid, g, game::OppositeColor(p.color),
                                       static_cast<game::Symmetry>(sy));
        const float v[3] = {value(r), score(r), std::sqrt(r.err2_outcome)};
        std::copy(v, v + 3,
                  rawv.begin() + kCs + kHl + kSymR + (ci * 8 + sy) * 3);
      }
    }
    const auto own = nn->LoadAndGetOwnership(tid, t.game, p.color);
    float o05 = 0, o08 = 0, oabs = 0;
    for (float o : own) {
      o05 += std::abs(o) < 0.5f;
      o08 += std::abs(o) < 0.8f;
      oabs += std::abs(o);
    }
    const auto& bd = t.game.board();
    auto count = [&](const auto& arr, Color c) {
      int x = 0;
      for (int i = 0; i < constants::kNumBoardLocs; ++i) x += arr[i] == c;
      return x;
    };
    const auto atari = bd.GetStonesInAtari(),
               lib2 = bd.GetStonesWithLiberties(2),
               lad = bd.GetLadderedStones();
    int stones = 0, nlad = 0;
    for (int i = 0; i < constants::kNumBoardLocs; ++i) {
      stones += p.board[i] != 0;
      nlad += lad[i] != 0;
    }
    const Color opp = game::OppositeColor(p.color);
    line += absl::StrFormat(
        "\t%.0f\t%.0f\t%.6f\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n", o05, o08,
        oabs / constants::kNumBoardLocs, count(atari, p.color),
        count(atari, opp), count(lib2, p.color), count(lib2, opp), nlad,
        static_cast<int>(bd.ko_loc() != game::kNoopLoc), stones);
    absl::MutexLock l(mu);
    std::fputs(line.c_str(), tsv);
    std::fflush(tsv);
    std::fwrite(r1.pi_improved.data(), sizeof(float), r1.pi_improved.size(),
                pols);
    std::fwrite(c800.data(), sizeof(float), c800.size(), pols);
    std::fflush(pols);
    std::fwrite(rawv.data(), sizeof(float), rawv.size(), raw);
    std::fflush(raw);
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
  std::FILE* raw = std::fopen((out_dir + "/raw.f32").c_str(), "wb");
  CHECK(tsv && arrs && raw);
  std::fputs(kHeader, tsv);
  std::vector<int> sizes;
  {
    std::ifstream f(absl::GetFlag(FLAGS_size_file));
    for (int x; f >> x;) sizes.push_back(x);
    CHECK(!sizes.empty());
    if (absl::GetFlag(FLAGS_size_by_idx))
      CHECK_GE(sizes.size(), positions.size());
  }
  absl::Mutex mu;
  std::vector<std::thread> threads;
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back(Worker, &nn_interface, t, num_threads, &positions,
                         &sizes, tsv, arrs, raw, &mu);
  }
  for (auto& t : threads) t.join();
  std::fclose(tsv);
  std::fclose(arrs);
  std::fclose(raw);
  return 0;
}
