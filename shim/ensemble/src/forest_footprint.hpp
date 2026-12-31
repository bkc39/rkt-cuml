#pragma once

#include <treelite/enum/tree_node_type.h>
#include <treelite/tree.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <variant>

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
        int64_t nodes = 0;
        int64_t bytes = 0;
        for (const auto& tree : preset.trees) {
          nodes += tree.num_nodes;
          bytes += category_bytes(tree);
        }
        bytes += nodes * host_and_device_bytes_per_node;
        if (shape.leaf_size > 1) {
          const int64_t leaves = (nodes + shape.n_trees) / 2;
          const int64_t value_bytes = shape.dtype == RR_DTYPE_FLOAT32
                                          ? int64_t{sizeof(float)}
                                          : int64_t{sizeof(double)};
          bytes += 2 * leaves * shape.leaf_size * value_bytes;
        }
        return bytes;
      },
      model.variant_);
}

}  // namespace cumlrkt::ensemble
