#include <thrust/find.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#include <cmath>
#include <cstdint>
#include <cuda/functional>
#include <cuda/std/bit>
#include <cuda/stream>
#include <limits>
#include <numeric>
#include <optional>
#include <rmm/exec_policy.hpp>
#include <type_traits>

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

// The bits of a T that is no NaN, as an integer in the T's order.
template <typename T>
using rank_of =
    std::conditional_t<sizeof(T) == sizeof(float), int32_t, int64_t>;

template <typename T>
__host__ __device__ rank_of<T> flipped(rank_of<T> rank) {
  return rank < 0 ? std::numeric_limits<rank_of<T>>::min() - rank : rank;
}

template <typename T>
__device__ rank_of<T> ranked(T value) {
  return flipped<T>(cuda::std::bit_cast<rank_of<T>>(value));
}

template <typename T>
struct itself {
  __device__ bool takes(T) const {
    return true;
  }
  __device__ T operator()(T y) const {
    return y;
  }
};

template <typename T>
struct distance {
  T from;
  double beyond;

  __device__ bool takes(T y) const {
    return (*this)(y) > beyond;
  }
  __device__ T operator()(T y) const {
    return y < from ? from - y : y - from;
  }
};

template <typename T, typename Of>
struct weight_up_to {
  target_rows<T> rows;
  Of of;
  rank_of<T> most;

  __device__ double operator()(int64_t i) const {
    const T y = target(rows, i);
    const bool in = counts(rows, i) && of.takes(y) && ranked(of(y)) <= most;
    if (!in) {
      return 0;
    }
    return rows.weights == nullptr ? 1 : rows.weights[i];
  }
};

// Bisects the values' bits, so it needs no memory to sort them in.
template <typename T, typename Of>
std::optional<T> lower_quantile(const target_rows<T>& rows, const Of& of,
                                double share, cuda::stream_ref stream) {
  const auto first = thrust::counting_iterator<int64_t>(0);
  const auto weight = [&](rank_of<T> most) {
    return thrust::transform_reduce(
        rmm::exec_policy(stream), first, first + rows.n,
        weight_up_to<T, Of>{rows, of, most}, 0.0, cuda::std::plus<double>{});
  };
  auto least = std::numeric_limits<rank_of<T>>::min();
  auto most = std::numeric_limits<rank_of<T>>::max();
  const double enough = weight(most) * share;
  if (enough == 0) {
    return std::nullopt;
  }
  while (least < most) {
    const auto middle = std::midpoint(least, most);
    if (weight(middle) >= enough) {
      most = middle;
    } else {
      least = middle + 1;
    }
  }
  return cuda::std::bit_cast<T>(flipped<T>(most));
}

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
T middle_target(const target_rows<T>& rows, cuda::stream_ref stream) {
  constexpr double half = 0.5;
  return *lower_quantile(rows, itself<T>{}, half, stream);
}

template <typename T>
double distance_within(const target_rows<T>& rows, T from, const near_rows& of,
                       cuda::stream_ref stream) {
  constexpr double any = -1;
  const double all =
      *lower_quantile(rows, distance<T>{from, any}, of.share, stream);
  if (all > of.equal) {
    return all;
  }
  const std::optional<T> others =
      lower_quantile(rows, distance<T>{from, of.equal}, of.share, stream);
  return others ? static_cast<double>(*others) : infinity;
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
  template T middle_target<T>(const target_rows<T>&, cuda::stream_ref);       \
  template double distance_within<T>(const target_rows<T>&, T,                \
                                     const near_rows&, cuda::stream_ref);     \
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
