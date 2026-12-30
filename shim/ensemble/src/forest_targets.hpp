#pragma once

#include <cstdint>
#include <cuda/stream>
#include <limits>

namespace cumlrkt::ensemble {

// The rows of positive weight, whose targets are y less the centre. Null
// weights are equal ones.
template <typename T>
struct target_rows {
  const T* y;
  const double* weights;
  int64_t n;
  double weight_sum;
  // Whether a tree adds up the weights, or counts each row as 1.
  bool summed;
  T centre = 0;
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

// The least target that is no less than half of the rows' weight.
template <typename T>
T middle_target(const target_rows<T>& rows, cuda::stream_ref stream);

// A share of the rows, and how far from a target counts as equal to it.
struct near_rows {
  double share;
  double equal;
};

// The least distance from a target that so many rows are within. Where those
// are equal to it, the same of the others, or infinity where there are none.
template <typename T>
double distance_within(const target_rows<T>& rows, T from, const near_rows& of,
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

// Of the rows that add most_part or less to a side's targets, where there is
// one.
constexpr double any_part = std::numeric_limits<double>::infinity();
template <typename T>
double gamma_deviance(const target_rows<T>& rows, double mean,
                      cuda::stream_ref stream, double most_part = any_part);
template <typename T>
double inverse_gaussian_deviance(const target_rows<T>& rows, double mean,
                                 cuda::stream_ref stream,
                                 double most_part = any_part);

// The targets less the centre, and 0 for the rows of weight 0.
template <typename T>
void centre_targets(const target_rows<T>& rows, T* into,
                    cuda::stream_ref stream);

}  // namespace cumlrkt::ensemble
