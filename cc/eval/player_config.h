#pragma once

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cc/mcts/constants.h"
#include "cc/mcts/search.h"

namespace eval {

/*
 * All per-player search options. Shared by both cur and cand.
 * Fields mirror the corresponding ABSL flags in main.cc (legacy) or are
 * config-file-only (parallel search knobs).
 */
struct PlayerSearchConfig {
  std::string name;

  // Gumbel
  int n = 128;
  // GTP only: if true, `n` is the root's total visit count after the search
  // (visits reused from the previous move's tree count, like KataGo's
  // maxVisits); each move searches max(1, n - root visits) new playouts.
  // If false, each move searches `n` new playouts (KataGo's maxPlayouts).
  bool n_counts_reused_visits = false;
  int k = 8;
  float noise_scaling = 1.0f;
  bool early_stopping_for_gumbel = false;

  // PUCT (shared between Gumbel's SearchRootPuct and parallel Search)
  bool use_puct = true;
  float c_puct = 1.0f;
  float c_puct_visit_scaling = 0.45f;
  bool var_scale_cpuct = false;
  bool use_puct_v = false;
  float c_puct_v_2 = 3.0f;
  float tau = 1.0f;

  // Root selection policy for parallel Search.
  // "visit_count" | "lcb" | "visit_count_sample"
  // Empty string = derive from the legacy use_lcb field below.
  std::string puct_root_policy = "";

  // Legacy bool kept for backward compat with existing config files.
  // Ignored when puct_root_policy is non-empty.
  bool use_lcb = true;

  // Score utility
  float score_weight = mcts::kDefaultScoreWeight;
  // "direct" | "integral"
  std::string score_utility_mode = "direct";

  // Other
  bool use_mcgs = false;
  bool use_bias_cache = false;
  float bias_cache_alpha = 0.8f;
  float bias_cache_lambda = 0.4f;
  bool enable_m3_bonus = false;
  int var_scale_prior_visits = 0;
  int m3_prior_visits = 20;
  bool enable_v_cat_var_scaling = false;
  int v_cat_var_scale_prior_visits = 10;
  float p_opt_weight = 0.0f;
  float root_p_opt_weight = -1.0f;  // < 0: same as p_opt_weight
  bool p_opt_geometric = false;
  float value_weight_exponent = 0.0f;  // KataGo valueWeightExponent; 0: off
  float root_fpu = 0.1f;
  float lcb_min_visit_frac = 0.0f;
  int sampling_num_moves = 0;
  float sampling_temperature = 0.0f;

  // --- Config-file-only parallel search knobs (no-op for Gumbel) ---

  // Number of parallel search worker threads per game.
  int num_threads_per_game = 1;

  // Time control (ms). 0 = disabled; use visit_budget instead.
  int time_ms = 0;

  // Enable pondering (search on opponent's time).
  bool enable_pondering = false;

  // cgos-genmove_analyze: also send the network's root ownership map (one
  // extra NN eval per move, after the search).
  bool cgos_ownership = false;

  // GTP `komi` is territory komi (e.g. Japanese 6.5). The net is area-trained,
  // so search with the area equivalent, komi + 1 (6.5 -> 7.5).
  bool territory_komi = false;

  // TimeControl::Flags bitmask. 0 = all factors disabled (fixed-visit mode).
  // Pass an integer literal or "all" (= ~0u, all flags on).
  uint32_t time_control_flags = 0;

  // Q function: "identity" | "virtual_loss" | "virtual_loss_soft"
  std::string q_fn = "virtual_loss_soft";

  // N function: "identity" | "virtual_visit"
  std::string n_fn = "virtual_visit";

  // Collision policy: "abort" | "retry" | "smart_retry" | "smart_retry_depth"
  std::string collision_policy = "smart_retry_depth";

  // Collision detector: "noop" | "n_in_flight" | "level_saturation" | "product"
  std::string collision_detector = "noop";

  // Virtual loss magnitude (negative). Applied when q_fn is "virtual_loss" or
  // "virtual_loss_soft".
  float vl_delta = -1.0f;

  // Maximum number of collision retries before aborting. Used by "retry" and
  // "smart_retry" collision policies.
  int max_collision_retries = 4;

  // "smart_retry_depth": fork at argmin gap / (i + 1 - c)^p over path index i
  // (root = 0); i + 1 - c <= 0 is ineligible. c = p = 0 is "smart_retry".
  float fork_depth_c = 0.8f;
  float fork_depth_p = 0.5f;

  // Search mode: "concurrent" | "batch"
  std::string search_mode = "concurrent";

  // Descent policy: "deterministic" | "bu_uct"
  std::string descent_policy = "deterministic";

  // BuUct descent: maximum allowed ratio of in-flight visits to total visits.
  float max_o_ratio = 1.0f;

  // GTP only: run round-free search when num_threads_per_game > 1 (workers
  // never wait for each other; see SignalKind::kRoundFree). false runs
  // round-based search.
  bool round_free = true;

  // GTP round-free search: NN engine batch size, at most num_threads_per_game
  // (the engine must be built for it). 0 = num_threads_per_game.
  int nn_batch_size = 0;

  // GTP round-free search: the shared NN cache has 2^nn_cache_log2_size slots
  // (0 disables it).
  int nn_cache_log2_size = 18;

  // GTP only: pondering stops once the tree holds this many MB of nodes.
  // 0 = auto: min(3/4 of RAM, RAM - 4 GiB) minus the NN cache's maximum size,
  // where RAM is physical RAM or the cgroup memory limit if lower.
  int ponder_max_tree_mb = 0;

  // 2026-11-30 flag + extend study (Gumbel path only). Gumbel non-root PUCT var
  // scaling prior visits (-1 = off; GumbelSearchParams default 10).
  // flag_ext_total > 0: search n, score the logistic flag (flag_model file: 12
  // means, 12 stds, 12 coefs, intercept, threshold, whitespace-separated); if p
  // >= threshold continue the same tree to flag_ext_total total visits and play
  // the continuation's move.
  int nonroot_var_scale_prior_visits = 10;
  int flag_ext_total = 0;
  std::string flag_model = "";
  std::vector<float> flag_w;
};

namespace internal {

inline std::string Trim(const std::string& s) {
  const size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  const size_t e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

inline bool ParseBool(const std::string& val) {
  return val == "true" || val == "1";
}

}  // namespace internal

/*
 * Parses a line-based config file into a PlayerSearchConfig.
 *
 * Format (one field per line):
 *   key: value
 *   # this is a comment
 *   (blank lines are ignored)
 *
 * All PlayerSearchConfig fields are recognised by their exact field name.
 * Unknown keys are silently ignored.
 * The `name` field is never set from the file; callers set it after parsing.
 */
// New playouts for a fixed-visit move: cfg.n, or with n_counts_reused_visits
// enough to bring a root with `root_n` visits to cfg.n (at least 1, so the
// search always produces fresh visit counts). An unevaluated root (n = 0) gains
// 1 visit from its own evaluation, so it counts as 1.
inline int NewPlayouts(const PlayerSearchConfig& cfg, const int root_n) {
  if (!cfg.n_counts_reused_visits) return cfg.n;
  return std::max(1, cfg.n - std::max(root_n, 1));
}

// Komi the search uses for a GTP `komi` value.
inline float SearchKomi(const PlayerSearchConfig& cfg, const float komi) {
  return cfg.territory_komi ? komi + 1.0f : komi;
}

inline PlayerSearchConfig ParsePlayerConfigFile(const std::string& path) {
  std::ifstream f(path);
  if (!f.is_open()) {
    throw std::runtime_error("Could not open player config file: " + path);
  }

  PlayerSearchConfig cfg;
  std::string line;
  while (std::getline(f, line)) {
    line = internal::Trim(line);
    if (line.empty() || line[0] == '#') continue;

    const size_t colon = line.find(':');
    if (colon == std::string::npos) continue;

    const std::string key = internal::Trim(line.substr(0, colon));
    const std::string val = internal::Trim(line.substr(colon + 1));

    // Gumbel
    if (key == "n")
      cfg.n = std::stoi(val);
    else if (key == "n_counts_reused_visits")
      cfg.n_counts_reused_visits = internal::ParseBool(val);
    else if (key == "k")
      cfg.k = std::stoi(val);
    else if (key == "noise_scaling")
      cfg.noise_scaling = std::stof(val);
    else if (key == "early_stopping_for_gumbel")
      cfg.early_stopping_for_gumbel = internal::ParseBool(val);
    else if (key == "nonroot_var_scale_prior_visits")
      cfg.nonroot_var_scale_prior_visits = std::stoi(val);
    else if (key == "flag_ext_total")
      cfg.flag_ext_total = std::stoi(val);
    else if (key == "flag_model") {
      cfg.flag_model = val;
      std::ifstream wf(val);
      for (float x; wf >> x;) cfg.flag_w.push_back(x);
      if (cfg.flag_w.size() != 38)
        throw std::runtime_error("flag_model needs 38 floats: " + val);
    }
    // PUCT (shared)
    else if (key == "use_puct")
      cfg.use_puct = internal::ParseBool(val);
    else if (key == "c_puct")
      cfg.c_puct = std::stof(val);
    else if (key == "c_puct_visit_scaling")
      cfg.c_puct_visit_scaling = std::stof(val);
    else if (key == "var_scale_cpuct")
      cfg.var_scale_cpuct = internal::ParseBool(val);
    else if (key == "use_puct_v")
      cfg.use_puct_v = internal::ParseBool(val);
    else if (key == "c_puct_v_2")
      cfg.c_puct_v_2 = std::stof(val);
    else if (key == "tau")
      cfg.tau = std::stof(val);
    else if (key == "puct_root_policy")
      cfg.puct_root_policy = val;
    else if (key == "use_lcb")
      cfg.use_lcb = internal::ParseBool(val);
    // Score utility
    else if (key == "score_weight")
      cfg.score_weight = std::stof(val);
    else if (key == "score_utility_mode")
      cfg.score_utility_mode = val;
    // Other
    else if (key == "use_mcgs")
      cfg.use_mcgs = internal::ParseBool(val);
    else if (key == "round_free")
      cfg.round_free = internal::ParseBool(val);
    else if (key == "nn_batch_size")
      cfg.nn_batch_size = std::stoi(val);
    else if (key == "nn_cache_log2_size")
      cfg.nn_cache_log2_size = std::stoi(val);
    else if (key == "ponder_max_tree_mb")
      cfg.ponder_max_tree_mb = std::stoi(val);
    else if (key == "use_bias_cache")
      cfg.use_bias_cache = internal::ParseBool(val);
    else if (key == "bias_cache_alpha")
      cfg.bias_cache_alpha = std::stof(val);
    else if (key == "bias_cache_lambda")
      cfg.bias_cache_lambda = std::stof(val);
    else if (key == "enable_m3_bonus")
      cfg.enable_m3_bonus = internal::ParseBool(val);
    else if (key == "var_scale_prior_visits")
      cfg.var_scale_prior_visits = std::stoi(val);
    else if (key == "m3_prior_visits")
      cfg.m3_prior_visits = std::stoi(val);
    else if (key == "enable_v_cat_var_scaling")
      cfg.enable_v_cat_var_scaling = internal::ParseBool(val);
    else if (key == "v_cat_var_scale_prior_visits")
      cfg.v_cat_var_scale_prior_visits = std::stoi(val);
    else if (key == "p_opt_weight")
      cfg.p_opt_weight = std::stof(val);
    else if (key == "root_fpu")
      cfg.root_fpu = std::stof(val);
    else if (key == "root_p_opt_weight")
      cfg.root_p_opt_weight = std::stof(val);
    else if (key == "p_opt_geometric")
      cfg.p_opt_geometric = internal::ParseBool(val);
    else if (key == "value_weight_exponent")
      cfg.value_weight_exponent = std::stof(val);
    else if (key == "lcb_min_visit_frac")
      cfg.lcb_min_visit_frac = std::stof(val);
    else if (key == "sampling_temperature")
      cfg.sampling_temperature = std::stof(val);
    else if (key == "sampling_num_moves")
      cfg.sampling_num_moves = std::stoi(val);
    // Parallel search knobs
    else if (key == "num_threads_per_game")
      cfg.num_threads_per_game = std::stoi(val);
    else if (key == "time_ms")
      cfg.time_ms = val == "auto" ? -1 : std::stoi(val);
    else if (key == "enable_pondering")
      cfg.enable_pondering = internal::ParseBool(val);
    else if (key == "cgos_ownership")
      cfg.cgos_ownership = internal::ParseBool(val);
    else if (key == "territory_komi")
      cfg.territory_komi = internal::ParseBool(val);
    else if (key == "time_control_flags")
      cfg.time_control_flags =
          (val == "all") ? ~0u : static_cast<uint32_t>(std::stoul(val));
    else if (key == "q_fn")
      cfg.q_fn = val;
    else if (key == "n_fn")
      cfg.n_fn = val;
    else if (key == "collision_policy")
      cfg.collision_policy = val;
    else if (key == "collision_detector")
      cfg.collision_detector = val;
    else if (key == "vl_delta")
      cfg.vl_delta = std::stof(val);
    else if (key == "max_collision_retries")
      cfg.max_collision_retries = std::stoi(val);
    else if (key == "fork_depth_c")
      cfg.fork_depth_c = std::stof(val);
    else if (key == "fork_depth_p")
      cfg.fork_depth_p = std::stof(val);
    else if (key == "search_mode")
      cfg.search_mode = val;
    else if (key == "descent_policy")
      cfg.descent_policy = val;
    else if (key == "max_o_ratio")
      cfg.max_o_ratio = std::stof(val);
    // Unknown keys are silently ignored.
  }
  return cfg;
}

/*
 * Formats two PlayerSearchConfig structs side-by-side and returns the string.
 *
 * Example output:
 *   Cur Config                        Cand Config
 *     n: 128                            n: 256
 *     k: 8                              k: 8
 *     ...
 */
inline std::string FormatPlayerConfigs(const PlayerSearchConfig& cur,
                                       const PlayerSearchConfig& cand) {
  using Row = std::tuple<std::string, std::string, std::string>;
  std::vector<Row> rows;

  auto b = [](bool v) -> std::string { return v ? "true" : "false"; };
  auto f = [](float v) -> std::string {
    std::ostringstream o;
    o << v;
    return o.str();
  };
  auto i_ = [](int v) -> std::string { return std::to_string(v); };
  auto s = [](const std::string& v) -> std::string { return v; };

#define ROW(field, fmt) \
  rows.emplace_back(#field, fmt(cur.field), fmt(cand.field))
  ROW(name, s);
  ROW(n, i_);
  ROW(k, i_);
  ROW(noise_scaling, f);
  ROW(early_stopping_for_gumbel, b);
  ROW(nonroot_var_scale_prior_visits, i_);
  ROW(flag_ext_total, i_);
  ROW(flag_model, s);
  ROW(use_puct, b);
  ROW(c_puct, f);
  ROW(c_puct_visit_scaling, f);
  ROW(var_scale_cpuct, b);
  ROW(use_puct_v, b);
  ROW(c_puct_v_2, f);
  ROW(tau, f);
  ROW(puct_root_policy, s);
  ROW(use_lcb, b);
  ROW(score_weight, f);
  ROW(score_utility_mode, s);
  ROW(use_mcgs, b);
  ROW(use_bias_cache, b);
  ROW(bias_cache_alpha, f);
  ROW(bias_cache_lambda, f);
  ROW(enable_m3_bonus, b);
  ROW(var_scale_prior_visits, i_);
  ROW(m3_prior_visits, i_);
  ROW(enable_v_cat_var_scaling, b);
  ROW(v_cat_var_scale_prior_visits, i_);
  ROW(p_opt_weight, f);
  ROW(root_fpu, f);
  ROW(root_p_opt_weight, f);
  ROW(p_opt_geometric, b);
  ROW(value_weight_exponent, f);
  ROW(lcb_min_visit_frac, f);
  ROW(sampling_temperature, f);
  ROW(sampling_num_moves, i_);
  ROW(num_threads_per_game, i_);
  ROW(time_ms, i_);
  ROW(enable_pondering, b);
  ROW(cgos_ownership, b);
  ROW(territory_komi, b);
  ROW(time_control_flags, i_);
  ROW(q_fn, s);
  ROW(n_fn, s);
  ROW(collision_policy, s);
  ROW(collision_detector, s);
  ROW(vl_delta, f);
  ROW(max_collision_retries, i_);
  ROW(fork_depth_c, f);
  ROW(fork_depth_p, f);
  ROW(search_mode, s);
  ROW(descent_policy, s);
  ROW(max_o_ratio, f);
  ROW(round_free, b);
  ROW(nn_batch_size, i_);
  ROW(nn_cache_log2_size, i_);
  ROW(ponder_max_tree_mb, i_);
  ROW(n_counts_reused_visits, b);
#undef ROW

  // Compute column widths.
  static constexpr size_t kIndent = 2;
  static constexpr size_t kColGap = 4;

  size_t key_w = 0, cur_w = 0;
  for (const auto& [k, c, d] : rows) {
    key_w = std::max(key_w, k.size());
    cur_w = std::max(cur_w, c.size());
  }

  std::ostringstream oss;
  const std::string indent(kIndent, ' ');

  // Header: "Cur Config" aligned over the left column, "Cand Config" over
  // right.
  size_t left_total = kIndent + key_w + 2 + cur_w + kColGap;
  oss << "Cur Config" << std::string(left_total - 10, ' ') << "Cand Config\n";

  for (const auto& [k, c, d] : rows) {
    std::string left = indent + k + ": " + c;
    if (left.size() < left_total)
      left += std::string(left_total - left.size(), ' ');
    oss << left << indent << k << ": " << d << "\n";
  }

  return oss.str();
}

// Parsing utils
mcts::ScoreUtilityParams MakeScoreUtilityParams(
    const eval::PlayerSearchConfig& cfg);

mcts::PuctParams MakePuctParams(const eval::PlayerSearchConfig& cfg);

// Converts a PlayerSearchConfig into Search::Params for parallel search.
// The Gumbel path in PlayEvalGame does not use this; it is here so that
// integrating parallel search is a mechanical substitution.
mcts::Search::Params MakeSearchParams(const eval::PlayerSearchConfig& cfg);

}  // namespace eval
