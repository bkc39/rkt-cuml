#pragma once

#include <cstdint>
#include <cuda/stream>

namespace cumlrkt::metrics {

void count_pairs(int64_t* counts, const int32_t* a, const int32_t* b, int64_t n,
                 int64_t k1, int64_t k2, cuda::stream_ref stream);

}  // namespace cumlrkt::metrics
