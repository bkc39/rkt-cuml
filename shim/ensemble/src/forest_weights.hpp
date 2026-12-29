#pragma once

#include <cstdint>
#include <cuda/stream>
#include <vector>

namespace cumlrkt::ensemble {

struct weight_profile {
  double sum;
  double least_positive;
  int64_t positive;
};

// The first row whose code is not from 0 to k - 1, or -1.
int64_t first_code_outside(const int32_t* codes, int64_t n, int64_t k,
                           cuda::stream_ref stream);

// out[i] = w[i] * class_weight[codes[i]]; a null factor is 1.
template <typename T>
void fold_weights(const T* w, const int32_t* codes, const double* class_weight,
                  int64_t n, double* out, cuda::stream_ref stream);

// The first row whose own weight, 1 if null, is positive and folded is 0, or
// -1.
template <typename T>
int64_t first_vanished(const T* w, const double* folded, int64_t n,
                       cuda::stream_ref stream);

weight_profile profile_of(const double* w, int64_t n, cuda::stream_ref stream);

// Each class's weight, added up in row order so that it repeats exactly.
template <typename T>
std::vector<double> class_totals(const T* w, const int32_t* codes, int64_t n,
                                 int64_t k, cuda::stream_ref stream);

}  // namespace cumlrkt::ensemble
