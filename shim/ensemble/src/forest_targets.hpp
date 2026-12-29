#pragma once

#include <cstdint>
#include <cuda/stream>

namespace cumlrkt::ensemble {

// The rows of positive weight. Null weights are equal ones.
template <typename T>
struct target_rows {
  const T* y;
  const double* weights;
  int64_t n;
  double weight_sum;
};

// A row's share is its weight over all of it.
struct target_profile {
  double least;
  double most;
  double least_positive;
  // The mean, in two parts: the row that adds most to it, and the others.
  double largest_part;
  double other_parts;
  // Of the positive targets.
  double positive_share;
  int64_t positive_rows;
};

template <typename T>
target_profile profile_targets(const target_rows<T>& rows,
                               cuda::stream_ref stream);

// The first row whose target is below 0, or is 0 where that is refused too, or
// -1.
template <typename T>
int64_t first_target_below(const target_rows<T>& rows, bool refuses_zero,
                           cuda::stream_ref stream);

// The mean over the rows of what a criterion measures from their mean, which is
// the most that all of a tree's splits can gain (objectives.cuh).
template <typename T>
double variance_over(const target_rows<T>& rows, double mean, double unit,
                     cuda::stream_ref stream);
template <typename T>
double poisson_deviance(const target_rows<T>& rows, double mean,
                        cuda::stream_ref stream);
template <typename T>
double gamma_deviance(const target_rows<T>& rows, double mean,
                      cuda::stream_ref stream);
template <typename T>
double inverse_gaussian_deviance(const target_rows<T>& rows, double mean,
                                 cuda::stream_ref stream);

}  // namespace cumlrkt::ensemble
