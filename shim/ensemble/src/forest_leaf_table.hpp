#pragma once

#include <treelite/tree.h>

#include <cstdint>
#include <variant>
#include <vector>

#include "forest_limits.hpp"

namespace cumlrkt::ensemble {

inline tree_size largest_tree(const treelite::Model& model) {
  return std::visit(
      [](const auto& preset) {
        tree_size largest{.tree = 0, .nodes = 0};
        int64_t t = 0;
        for (const auto& tree : preset.trees) {
          if (tree.num_nodes > largest.nodes) {
            largest = {.tree = t, .nodes = tree.num_nodes};
          }
          ++t;
        }
        return largest;
      },
      model.variant_);
}

inline std::vector<uint8_t> one_node_trees(const treelite::Model& model) {
  return std::visit(
      [](const auto& preset) {
        std::vector<uint8_t> one_node;
        one_node.reserve(preset.trees.size());
        for (const auto& tree : preset.trees) {
          one_node.push_back(static_cast<uint8_t>(tree.num_nodes == 1));
        }
        return one_node;
      },
      model.variant_);
}

// Tree t's node n is node roots[t] + n of the forest; its leaf's values start
// at leaves[roots[t] + n].
template <typename T>
struct leaf_table {
  std::vector<int64_t> roots;
  std::vector<int64_t> leaves;
  std::vector<T> values;
};

template <typename T>
leaf_table<T> leaves_of(const treelite::Model& model) {
  leaf_table<T> table;
  const auto& preset = std::get<treelite::ModelPreset<T, T>>(model.variant_);
  for (const auto& tree : preset.trees) {
    table.roots.push_back(static_cast<int64_t>(table.leaves.size()));
    for (int node = 0; node < tree.num_nodes; ++node) {
      table.leaves.push_back(static_cast<int64_t>(table.values.size()));
      if (tree.HasLeafVector(node)) {
        const std::vector<T> values = tree.LeafVector(node);
        table.values.insert(table.values.end(), values.begin(), values.end());
      } else if (tree.IsLeaf(node)) {
        table.values.push_back(tree.LeafValue(node));
      }
    }
  }
  return table;
}

}  // namespace cumlrkt::ensemble
