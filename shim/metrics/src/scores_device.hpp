#pragma once

#include <cstdint>
#include <cuda/stream>

#include "cumlrkt/r2.hpp"

namespace cumlrkt::metrics {

struct matched {
  double correct;
  double total;
};

template <typename T, typename P>
double squared_error_of(const T* y, const P* p, int64_t n, int64_t d,
                        sample_weights w, cuda::stream_ref stream);

template <typename A, typename B>
matched matches_of(const A* a, const B* b, int64_t n, sample_weights w,
                   cuda::stream_ref stream);

}  // namespace cumlrkt::metrics
