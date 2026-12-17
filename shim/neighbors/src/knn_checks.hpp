#pragma once

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <format>
#include <rmm/cuda_stream_view.hpp>
#include <utility>

#include "cumlrkt/common.hpp"
#include "cumlrkt/limits.hpp"
#include "cumlrkt/rows.hpp"
#include "cumlrkt/support.hpp"
#include "metrics.hpp"

namespace cumlrkt::neighbors {

template <typename T>
std::pair<int64_t, double> first_flat_row(const T* x, int64_t n, int64_t d,
                                          double threshold,
                                          rmm::cuda_stream_view stream);

template <typename T>
void require_bounded(const char* name, const matrix<T, int64_t>& x,
                     rmm::cuda_stream_view stream) {
  require_finite(name, x, stream);
  const auto [row, squared] =
      first_large_row(x.data, x.n, x.d, most_squared_norm, stream);
  if (row >= 0) {
    throw logic_error(
        std::format("{}: row {}: expected a squared norm of at most {}, got {}",
                    name, row, printed(most_squared_norm), printed(squared)));
  }
}

template <typename T>
void require_normed(const char* name, const matrix<T, int64_t>& x,
                    rmm::cuda_stream_view stream) {
  const T least = static_cast<T>(static_cast<double>(x.d) * FLT_MIN);
  const auto [row, squared] =
      first_normless_row(x.data, x.n, x.d, least, stream);
  if (row >= 0) {
    throw logic_error(std::format(
        "{}: row {}: expected a squared norm of at least {} under cosine, "
        "got {}",
        name, row, printed(static_cast<double>(least)),
        printed(static_cast<double>(squared))));
  }
}

template <typename T>
void require_unflat(const char* name, const matrix<T, int64_t>& x,
                    rmm::cuda_stream_view stream) {
  const double threshold = correlation_threshold(x.d);
  const auto [row, ratio] = first_flat_row(x.data, x.n, x.d, threshold, stream);
  if (row >= 0) {
    throw logic_error(std::format(
        "{}: row {}: expected a row that is not constant under correlation "
        "(centred squared norm at least {} times its squared norm), got {}",
        name, row, printed(threshold), printed(ratio)));
  }
}

template <typename T>
void require_nonnegative(const char* name, const matrix<T, int64_t>& x,
                         rmm::cuda_stream_view stream) {
  const int64_t i = first_negative(x.data, x.n * x.d, stream);
  if (i >= 0) {
    throw logic_error(
        std::format("{}: row {}, column {}: expected a nonnegative value under "
                    "jensenshannon, got {}",
                    name, i / x.d, i % x.d,
                    printed(static_cast<double>(read_one(x.data, i, stream)))));
  }
}

inline void require_minkowski_p(int32_t metric, double p) {
  if (metric != CUML_NEIGHBORS_METRIC_MINKOWSKI ||
      (p >= 1.0 && p <= most_float)) {
    return;
  }
  throw logic_error(
      std::format("p: expected a real from 1 to {} under minkowski, got {}",
                  printed(most_float), printed(p)));
}

inline void require_shaped(const char* name, int32_t metric, int64_t d) {
  if (metric == CUML_NEIGHBORS_METRIC_HAVERSINE && d != 2) {
    throw logic_error(std::format(
        "metric 'haversine: {}: expected 2 columns (latitude and longitude in "
        "radians), got {}",
        name, d));
  }
  if (metric == CUML_NEIGHBORS_METRIC_CORRELATION && d < 2) {
    throw logic_error(std::format(
        "metric 'correlation: {}: expected at least 2 columns, got {}", name,
        d));
  }
}

inline bool overflow_checked(int32_t metric, double p) {
  return metric == CUML_NEIGHBORS_METRIC_MINKOWSKI &&
         p > minkowski_checked_above;
}

inline void require_minkowski_sums(const char* name, double largest, double p,
                                   int64_t d) {
  const double bound = minkowski_bound(largest, p, d);
  if (bound > most_minkowski_sum) {
    throw logic_error(std::format(
        "{}: the sum of |x − y|^p can overflow float32 (bound {}); rescale X "
        "or lower #:p",
        name, printed(bound)));
  }
}

template <typename T>
void require_searchable(const char* name, const matrix<T, int64_t>& x,
                        int32_t metric, rmm::cuda_stream_view stream) {
  switch (metric) {
    case CUML_NEIGHBORS_METRIC_COSINE:
      require_normed(name, x, stream);
      break;
    case CUML_NEIGHBORS_METRIC_CORRELATION:
      require_unflat(name, x, stream);
      break;
    case CUML_NEIGHBORS_METRIC_JENSENSHANNON:
      require_nonnegative(name, x, stream);
      break;
    default:
      break;
  }
}

template <typename T>
void require_rows(const char* name, const matrix<T, int64_t>& x, int32_t metric,
                  double p, rmm::cuda_stream_view stream) {
  require_bounded(name, x, stream);
  require_searchable(name, x, metric, stream);
  if (overflow_checked(metric, p)) {
    require_minkowski_sums(name, largest_magnitude(x.data, x.n * x.d, stream),
                           p, x.d);
  }
}

}  // namespace cumlrkt::neighbors
