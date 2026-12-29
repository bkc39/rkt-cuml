#pragma once

#include <cstdint>
#include <cuda/stream>

#include "forest_targets.hpp"

namespace cumlrkt::ensemble {

// What the rows of one tree weigh. A bootstrap spends the weights on its draws
// and then counts each row as 1.
struct tree_weight {
  double sum;
  double least;
  // Weights that the bins add up.
  bool summed;
};

// A regression forest that cuML can grow from these targets. Where its gains
// overflow, vanish or drown in rounding it leaves a node whole and says
// nothing.
template <typename T>
void require_targets(const target_rows<T>& rows, const tree_weight& tree,
                     int32_t criterion, int32_t n_estimators,
                     cuda::stream_ref stream);

}  // namespace cumlrkt::ensemble
