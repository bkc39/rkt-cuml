#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "cumlrkt/limits.hpp"
#include "cumlrkt/neighbors.h"

namespace cumlrkt::neighbors {

inline constexpr std::array<int32_t, 11> accepted_metrics{
    CUML_NEIGHBORS_METRIC_SQEUCLIDEAN,   CUML_NEIGHBORS_METRIC_EUCLIDEAN,
    CUML_NEIGHBORS_METRIC_COSINE,        CUML_NEIGHBORS_METRIC_MANHATTAN,
    CUML_NEIGHBORS_METRIC_INNER_PRODUCT, CUML_NEIGHBORS_METRIC_CHEBYSHEV,
    CUML_NEIGHBORS_METRIC_CANBERRA,      CUML_NEIGHBORS_METRIC_MINKOWSKI,
    CUML_NEIGHBORS_METRIC_CORRELATION,   CUML_NEIGHBORS_METRIC_HAVERSINE,
    CUML_NEIGHBORS_METRIC_JENSENSHANNON};

constexpr bool accepted_metric(int32_t code) {
  return std::ranges::find(accepted_metrics, code) != accepted_metrics.end();
}

inline constexpr double unit_roundoff = 0x1p-24;

constexpr double gamma_of(int64_t k) {
  const double ku = static_cast<double>(k) * unit_roundoff;
  return ku / (1.0 - ku);
}

inline constexpr double flat_factor = 4.0;

constexpr double correlation_threshold(int64_t d) {
  return flat_factor * gamma_of(d + 2);
}

inline constexpr double most_minkowski_sum = most_float / overflow_margin;

inline constexpr double minkowski_checked_above = 2.0;

constexpr float searched_p(int32_t metric, double p) {
  return metric == CUML_NEIGHBORS_METRIC_MINKOWSKI ? static_cast<float>(p)
                                                   : 0.0F;
}

inline double minkowski_bound(double largest, double p, int64_t d) {
  return std::pow(largest + largest, p) * static_cast<double>(d);
}

}  // namespace cumlrkt::neighbors
