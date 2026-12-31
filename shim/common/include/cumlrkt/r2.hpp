#pragma once

#include <cstdint>
#include <cuda/stream>

namespace cumlrkt {

struct sample_weights {
  const float* single;
  const double* wide;
  int exponent;
};

// The share of y's variance that p explains, over the rows of positive weight.
template <typename T, typename P>
double r2_of(const T* y, const P* p, int64_t n, sample_weights w,
             cuda::stream_ref stream);

}  // namespace cumlrkt
