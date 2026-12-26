#pragma once

#include <treelite/enum/operator.h>
#include <treelite/enum/tree_node_type.h>
#include <treelite/tree.h>

#include <algorithm>
#include <limits>
#include <ranges>
#include <variant>

namespace cumlrkt::ensemble {

// nvForest reads x <= t as x < nextafter(t, inf), which at t = +inf is wrong
// for x = +inf and for nothing else. scikit-learn splits missing values from
// the rest with such a threshold.
template <typename T>
bool splits_at_infinity(const treelite::Tree<T, T>& tree) {
  return std::ranges::any_of(std::views::iota(0, tree.num_nodes), [&](int i) {
    if (tree.NodeType(i) != treelite::TreeNodeType::kNumericalTestNode) {
      return false;
    }
    const treelite::Operator op = tree.ComparisonOp(i);
    return (op == treelite::Operator::kLE || op == treelite::Operator::kGT) &&
           tree.Threshold(i) == std::numeric_limits<T>::infinity();
  });
}

inline bool splits_at_infinity(const treelite::Model& model) {
  return std::visit(
      [](const auto& preset) {
        return std::ranges::any_of(preset.trees, [](const auto& tree) {
          return splits_at_infinity(tree);
        });
      },
      model.variant_);
}

}  // namespace cumlrkt::ensemble
