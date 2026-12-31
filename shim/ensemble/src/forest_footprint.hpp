#pragma once

#include <treelite/enum/tree_node_type.h>
#include <treelite/tree.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <variant>

#include "forest_leaf_table.hpp"
#include "forest_scan.hpp"

namespace cumlrkt::ensemble {

// The host keeps each split's categories, and the device a bit for each up to
// the largest, in words as wide as a threshold, after a word for their number.
template <typename T>
int64_t category_bytes(const treelite::Tree<T, T>& tree) {
  constexpr int64_t word_bits =
      std::numeric_limits<uint8_t>::digits * static_cast<int64_t>(sizeof(T));
  int64_t bytes = 0;
  for (int node = 0; node < tree.num_nodes; ++node) {
    if (tree.NodeType(node) != treelite::TreeNodeType::kCategoricalTestNode) {
      continue;
    }
    const auto categories = tree.CategoryList(node);
    const int64_t largest =
        categories.empty() ? 0 : *std::ranges::max_element(categories);
    const int64_t words = 2 + (largest / word_bits);
    bytes += (static_cast<int64_t>(categories.size() * sizeof(uint32_t))) +
             (words * static_cast<int64_t>(sizeof(T)));
  }
  return bytes;
}

// Bytes a loaded forest holds, on the host and the device together.
inline int64_t footprint(const treelite::Model& model,
                         const forest_shape& shape) {
  constexpr int64_t host_and_device_bytes_per_node = 112;
  return std::visit(
      [&](const auto& preset) {
        const forest_counts counts = counted(model);
        int64_t bytes = counts.nodes * host_and_device_bytes_per_node;
        for (const auto& tree : preset.trees) {
          bytes += category_bytes(tree);
        }
        if (shape.leaf_size > 1) {
          bytes += 2 * counts.leaves * shape.leaf_size * shape.value_bytes();
        }
        return bytes;
      },
      model.variant_);
}

// Bytes of the leaves that sums in the shim keep on the device.
inline int64_t device_leaves_footprint(const treelite::Model& model,
                                       const forest_shape& shape) {
  const forest_counts counts = counted(model);
  return ((shape.n_trees + counts.nodes) *
          static_cast<int64_t>(sizeof(int64_t))) +
         (((counts.leaves * shape.leaf_size) + shape.n_outputs) *
          shape.value_bytes());
}

}  // namespace cumlrkt::ensemble
