#pragma once

#include <cstdint>

namespace cumlrkt::ensemble {

template <typename T>
__device__ int64_t first_maximum(const T* row, int64_t k) {
  int64_t best = 0;
  for (int64_t c = 1; c < k; ++c) {
    best = row[c] > row[best] ? c : best;
  }
  return best;
}

}  // namespace cumlrkt::ensemble
