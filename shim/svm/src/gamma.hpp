#pragma once

#include <cstdint>
#include <cuda/stream>

namespace cumlrkt::svm {

template <typename T>
T element_variance(const T* x, int64_t count, cuda::stream_ref stream);

template <typename T>
double scale_gamma(const T* x, int64_t n, int64_t d, cuda::stream_ref stream);

}  // namespace cumlrkt::svm
