#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "cc/constants/constants.h"
#include "cc/mcts/tree.h"

namespace eval {
using ::mcts::Lcb;
using ::mcts::NAction;
using ::mcts::QOutcome;
using ::mcts::TreeNode;
using ::mcts::Ucb;
using ::mcts::VOutcome;
inline float FlagProb(
    TreeNode* root,
    const std::array<float, constants::kMaxMovesPerPosition>& at,
    const std::vector<float>& w, float* xout = nullptr) {
  const auto& pr = root->move_probs;
  int a1 = -1, a2 = -1;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    const float n = NAction(root, a);
    if (n <= 0) continue;
    if (a1 < 0 || n > NAction(root, a1)) {
      a2 = a1;
      a1 = a;
    } else if (a2 < 0 || n > NAction(root, a2)) {
      a2 = a;
    }
  }
  auto cq = [&](int a) { return a < 0 ? 0.0f : QOutcome(root, a); };
  auto cvar = [&](int a) {
    const TreeNode* c =
        a < 0 ? nullptr : root->children[a].load(std::memory_order_relaxed);
    return c == nullptr ? 0.0f : static_cast<float>(c->v_outcome_var);
  };
  auto cerr = [&](int a) {
    const TreeNode* c =
        a < 0 ? nullptr : root->children[a].load(std::memory_order_relaxed);
    return c == nullptr ? 0.0f : c->init_err_est;
  };
  const float root_err = root->init_err_est, root_nn_q = root->init_outcome_est,
              root_q = VOutcome(root), root_var = root->v_outcome_var;
  const float lu =
      (a1 < 0 || a2 < 0) ? 0.0f : Lcb(root, a1, 0.05f) - Ucb(root, a2, 0.05f);
  double ent = 0, kl = 0;
  float m1 = 0, m2 = 0;
  for (int a = 0; a < constants::kMaxMovesPerPosition; ++a) {
    ent -= pr[a] * std::log(pr[a] + 1e-12);
    if (at[a] > 0) kl += at[a] * std::log(at[a] / (pr[a] + 1e-10));
    if (at[a] > m1) {
      m2 = m1;
      m1 = at[a];
    } else if (at[a] > m2) {
      m2 = at[a];
    }
  }
  kl = std::max(kl, 0.0);
  const float x[12] = {std::log(root_err + 1e-2f),
                       std::log((cerr(a1) + cerr(a2)) / 2 + 1e-2f),
                       std::abs(root_nn_q),
                       static_cast<float>(ent),
                       std::log(root_var + 1e-3f),
                       std::log((cvar(a1) + cvar(a2)) / 2 + 1e-3f),
                       std::log(std::abs(root_nn_q - root_q) + 1e-2f),
                       lu,
                       std::log(std::abs(cq(a1) - cq(a2)) + 1e-3f),
                       static_cast<float>(std::log(kl + 1e-2)),
                       std::log(1 - m1 + 1e-3f),
                       std::log(m1 - m2 + 1e-3f)};
  if (xout != nullptr) std::copy(x, x + 12, xout);
  double z = w[36];
  for (int i = 0; i < 12; ++i) z += w[24 + i] * (x[i] - w[i]) / w[12 + i];
  return static_cast<float>(1 / (1 + std::exp(-z)));
}
}  // namespace eval
