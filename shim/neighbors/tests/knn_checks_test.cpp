#include "../src/knn_checks.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "../src/metrics.hpp"
#include "neighbors_fixture.hpp"

namespace cumlrkt::test {
namespace {

using neighbors::correlation_threshold;
using neighbors::first_flat_row;

constexpr int64_t width = 4;

std::vector<double> spread_by(double e) {
  return {1.0, 1.0, 1.0, 1.0 + e};
}

double ratio_of(const std::vector<double>& row) {
  double sum = 0.0;
  double squared = 0.0;
  for (const double v : row) {
    sum += v;
    squared += v * v;
  }
  const double mean = sum / static_cast<double>(row.size());
  double spread = 0.0;
  for (const double v : row) {
    spread += (v - mean) * (v - mean);
  }
  return spread / squared;
}

int64_t flat_row(const std::vector<double>& x, int64_t d) {
  const auto device = on_device(x);
  const auto n = static_cast<int64_t>(x.size()) / d;
  return first_flat_row(device.data(), n, d, correlation_threshold(d),
                        rmm::cuda_stream_default)
      .first;
}

TEST(KnnChecks, TheCorrelationThresholdIsFourGammaDPlusTwo) {
  const double u = 0x1p-24;
  EXPECT_DOUBLE_EQ(correlation_threshold(width), 4 * (6 * u / (1 - 6 * u)));
}

TEST(KnnChecks, FlatRowsAtAndJustPastTheThreshold) {
  CUMLRKT_REQUIRE_GPU();
  const double threshold = correlation_threshold(width);
  double e = 1.0;
  while (ratio_of(spread_by(e / 2)) >= threshold) {
    e /= 2;
  }
  const double below = e / 2;
  ASSERT_GE(ratio_of(spread_by(e)), threshold);
  ASSERT_LT(ratio_of(spread_by(below)), threshold);
  const std::vector<double> spread{0.5, -1.0, 2.0, 3.0};
  std::vector<double> x = spread;
  const std::vector<double> kept = spread_by(e);
  x.insert(x.end(), kept.begin(), kept.end());
  EXPECT_EQ(flat_row(x, width), -1);
  const std::vector<double> flat = spread_by(below);
  x.insert(x.end(), flat.begin(), flat.end());
  EXPECT_EQ(flat_row(x, width), 2);
}

TEST(KnnChecks, ZeroAndConstantRowsAreFlat) {
  CUMLRKT_REQUIRE_GPU();
  EXPECT_EQ(flat_row({1.0, 2.0, 0.0, 0.0}, 2), 1);
  EXPECT_EQ(flat_row({1.0, 2.0, 1.5, 1.5}, 2), 1);
  EXPECT_EQ(flat_row({1.0, 2.0, -1.5, 1.5}, 2), -1);
}

TEST(KnnChecks, MinkowskiSumsAtAndPastTheBound) {
  const double most = neighbors::most_minkowski_sum;
  const double huge = 1e30;
  const double euclidean = 2.0;
  const double half = 0.5;
  const double steep = 60.0;
  const double cubic = 3.0;
  const double edge = std::pow(most / 4, 1.0 / cubic) / 2;
  const double under = edge * 0.999;
  const double over = edge * 1.001;
  const double large = 30.0;
  EXPECT_FALSE(
      neighbors::overflow_checked(CUML_NEIGHBORS_METRIC_MINKOWSKI, euclidean));
  EXPECT_FALSE(
      neighbors::overflow_checked(CUML_NEIGHBORS_METRIC_EUCLIDEAN, cubic));
  EXPECT_TRUE(
      neighbors::overflow_checked(CUML_NEIGHBORS_METRIC_MINKOWSKI, cubic));
  EXPECT_THROW(neighbors::require_minkowski_sums("X", huge, euclidean, 1),
               cumlrkt::logic_error);
  EXPECT_NO_THROW(neighbors::require_minkowski_sums("X", half, steep, 64));
  EXPECT_NO_THROW(neighbors::require_minkowski_sums("X", under, cubic, 4));
  EXPECT_THROW(neighbors::require_minkowski_sums("X", over, cubic, 4),
               cumlrkt::logic_error);
  EXPECT_THROW(neighbors::require_minkowski_sums("X", large, steep, 3),
               cumlrkt::logic_error);
}

TEST(KnnChecks, OnlyMinkowskiPassesItsPToCuvs) {
  const double beyond_float = 1e300;
  const double cubic = 3.0;
  EXPECT_EQ(
      neighbors::searched_p(CUML_NEIGHBORS_METRIC_EUCLIDEAN, beyond_float),
      0.0F);
  EXPECT_EQ(neighbors::searched_p(CUML_NEIGHBORS_METRIC_CHEBYSHEV, cubic),
            0.0F);
  EXPECT_EQ(neighbors::searched_p(CUML_NEIGHBORS_METRIC_MINKOWSKI, cubic),
            static_cast<float>(cubic));
}

TEST(KnnChecks, OnlyTheElevenDenseCodesAreAccepted) {
  const int32_t past_last_code = 25;
  std::vector<int32_t> accepted;
  for (int32_t code = -1; code < past_last_code; ++code) {
    if (neighbors::accepted_metric(code)) {
      accepted.push_back(code);
    }
  }
  EXPECT_EQ(accepted,
            (std::vector<int32_t>{0, 1, 2, 3, 6, 7, 8, 9, 10, 13, 15}));
}

}  // namespace
}  // namespace cumlrkt::test
