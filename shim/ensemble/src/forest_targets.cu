#include <thrust/find.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#include <cmath>
#include <cstdint>
#include <cuda/functional>
#include <cuda/stream>
#include <limits>
#include <rmm/exec_policy.hpp>

#include "forest_targets.hpp"

namespace cumlrkt::ensemble {

namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

template <typename T>
__device__ bool counts(const target_rows<T>& rows, int64_t i) {
  return rows.weights == nullptr || rows.weights[i] > 0;
}

template <typename T>
__device__ double share(const target_rows<T>& rows, int64_t i) {
  return (rows.weights == nullptr ? 1.0 : rows.weights[i]) / rows.weight_sum;
}

template <typename T>
__device__ T target(const target_rows<T>& rows, int64_t i) {
  return rows.y[i] - rows.centre;
}

template <typename T>
struct profiled {
  target_rows<T> rows;

  __device__ target_profile operator()(int64_t i) const {
    if (!counts(rows, i)) {
      return {infinity, -infinity, infinity, 0, 0, 0, 0};
    }
    const auto y = static_cast<double>(target(rows, i));
    const double of_all = share(rows, i);
    const double part = of_all * y;
    return {y,
            y,
            y > 0 ? y : infinity,
            part > 0 ? part : 0,
            part > 0 ? 0 : part,
            y > 0 ? of_all : 0,
            y > 0 ? 1 : 0};
  }
};

struct merged {
  __device__ target_profile operator()(const target_profile& a,
                                       const target_profile& b) const {
    return {
        fmin(a.least, b.least),
        fmax(a.most, b.most),
        fmin(a.least_positive, b.least_positive),
        fmax(a.largest_part, b.largest_part),
        a.other_parts + b.other_parts + fmin(a.largest_part, b.largest_part),
        a.positive_share + b.positive_share,
        a.positive_rows + b.positive_rows};
  }
};

template <typename T>
struct below {
  target_rows<T> rows;
  bool refuses_zero;

  __device__ bool operator()(int64_t i) const {
    return counts(rows, i) &&
           (rows.y[i] < 0 || (refuses_zero && rows.y[i] == 0));
  }
};

struct squared {
  double mean;
  double unit;

  __device__ double operator()(double y) const {
    const double off = (y / unit) - (mean / unit);
    return off * off;
  }
};

struct poisson {
  double mean;

  __device__ double operator()(double y) const {
    const double off = (y - mean) / mean;
    return mean * (off > -1 ? ((1 + off) * log1p(off)) - off : 1);
  }
};

struct gamma_unit {
  double mean;

  __device__ double operator()(double y) const {
    const double off = (y - mean) / mean;
    return off - log1p(off);
  }
};

struct inverse_gaussian {
  double mean;

  __device__ double operator()(double y) const {
    const double off = (y - mean) / mean;
    return off * off / (2 * (1 + off)) / mean;
  }
};

template <typename T, typename Unit>
struct weighed {
  target_rows<T> rows;
  Unit unit;
  double most_part;

  __device__ double operator()(int64_t i) const {
    const double of_all = counts(rows, i) ? share(rows, i) : 0;
    const auto y = static_cast<double>(target(rows, i));
    const double part = rows.summed ? rows.weights[i] * y : y;
    return of_all > 0 && part <= most_part ? of_all * unit(y) : 0;
  }
};

template <typename T>
struct centred {
  target_rows<T> rows;

  __device__ T operator()(int64_t i) const {
    return counts(rows, i) ? target(rows, i) : T{0};
  }
};

template <typename T, typename Unit>
double mean_of(const target_rows<T>& rows, const Unit& unit,
               cuda::stream_ref stream, double most_part = any_part) {
  const auto first = thrust::counting_iterator<int64_t>(0);
  return thrust::transform_reduce(
      rmm::exec_policy(stream), first, first + rows.n,
      weighed<T, Unit>{rows, unit, most_part}, 0.0, cuda::std::plus<double>{});
}

}  // namespace

template <typename T>
target_profile profile_targets(const target_rows<T>& rows,
                               cuda::stream_ref stream) {
  const auto first = thrust::counting_iterator<int64_t>(0);
  return thrust::transform_reduce(
      rmm::exec_policy(stream), first, first + rows.n, profiled<T>{rows},
      target_profile{infinity, -infinity, infinity, 0, 0, 0, 0}, merged{});
}

template <typename T>
int64_t first_target_below(const target_rows<T>& rows, bool refuses_zero,
                           cuda::stream_ref stream) {
  const auto first = thrust::counting_iterator<int64_t>(0);
  const auto found =
      thrust::find_if(rmm::exec_policy(stream), first, first + rows.n,
                      below<T>{rows, refuses_zero});
  return found == first + rows.n ? -1 : *found;
}

template <typename T>
double variance_over(const target_rows<T>& rows, double mean, double unit,
                     cuda::stream_ref stream) {
  return mean_of(rows, squared{mean, unit}, stream);
}

template <typename T>
double poisson_deviance(const target_rows<T>& rows, double mean,
                        cuda::stream_ref stream) {
  return mean_of(rows, poisson{mean}, stream);
}

template <typename T>
double gamma_deviance(const target_rows<T>& rows, double mean,
                      cuda::stream_ref stream, double most_part) {
  return mean_of(rows, gamma_unit{mean}, stream, most_part);
}

template <typename T>
double inverse_gaussian_deviance(const target_rows<T>& rows, double mean,
                                 cuda::stream_ref stream, double most_part) {
  return mean_of(rows, inverse_gaussian{mean}, stream, most_part);
}

template <typename T>
void centre_targets(const target_rows<T>& rows, T* into,
                    cuda::stream_ref stream) {
  const auto first = thrust::counting_iterator<int64_t>(0);
  thrust::transform(rmm::exec_policy(stream), first, first + rows.n, into,
                    centred<T>{rows});
}

#define CUMLRKT_TARGETS(T)                                                    \
  template target_profile profile_targets<T>(const target_rows<T>&,           \
                                             cuda::stream_ref);               \
  template int64_t first_target_below<T>(const target_rows<T>&, bool,         \
                                         cuda::stream_ref);                   \
  template double variance_over<T>(const target_rows<T>&, double, double,     \
                                   cuda::stream_ref);                         \
  template double poisson_deviance<T>(const target_rows<T>&, double,          \
                                      cuda::stream_ref);                      \
  template double gamma_deviance<T>(const target_rows<T>&, double,            \
                                    cuda::stream_ref, double);                \
  template double inverse_gaussian_deviance<T>(const target_rows<T>&, double, \
                                               cuda::stream_ref, double);     \
  template void centre_targets<T>(const target_rows<T>&, T*, cuda::stream_ref);

CUMLRKT_TARGETS(float)
CUMLRKT_TARGETS(double)

}  // namespace cumlrkt::ensemble
