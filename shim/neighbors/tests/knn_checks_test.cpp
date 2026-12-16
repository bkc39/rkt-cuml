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
  std::vector<double> x = {0.5, -1.0, 2.0, 3.0};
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
  EXPECT_NO_THROW(neighbors::require_minkowski_sums("X", 1e30, 2.0, 1));
  EXPECT_NO_THROW(neighbors::require_minkowski_sums("X", 0.5, 60.0, 64));
  const double edge = std::pow(most / 4, 1.0 / 3) / 2;
  EXPECT_NO_THROW(neighbors::require_minkowski_sums("X", edge * 0.999, 3.0, 4));
  EXPECT_THROW(neighbors::require_minkowski_sums("X", edge * 1.001, 3.0, 4),
               cumlrkt::logic_error);
  EXPECT_THROW(neighbors::require_minkowski_sums("X", 30.0, 60.0, 3),
               cumlrkt::logic_error);
}

TEST(KnnChecks, OnlyTheElevenDenseCodesAreAccepted) {
  std::vector<int32_t> accepted;
  for (int32_t code = -1; code < 25; ++code) {
    if (neighbors::accepted_metric(code)) {
      accepted.push_back(code);
    }
  }
  EXPECT_EQ(accepted,
            (std::vector<int32_t>{0, 1, 2, 3, 6, 7, 8, 9, 10, 13, 15}));
}

}  // namespace
}  // namespace cumlrkt::test
