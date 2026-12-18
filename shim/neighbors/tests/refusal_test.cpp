#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "cumlrkt/neighbors.h"
#include "neighbors_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int64_t rows = 6;
constexpr int64_t cols = 3;
constexpr int64_t quiet_peak = int64_t{64} << 10;
constexpr double nan = std::numeric_limits<double>::quiet_NaN();
constexpr double inf = std::numeric_limits<double>::infinity();

constexpr double grid_base = 0.25;
constexpr double grid_step = 0.5;
constexpr int64_t grid_stride = 7;
constexpr int64_t grid_levels = 11;

std::vector<double> grid() {
  std::vector<double> x;
  x.reserve(static_cast<std::size_t>(rows * cols));
  for (int64_t i = 0; i < rows * cols; ++i) {
    x.push_back(grid_base + (grid_step * static_cast<double>((i * grid_stride) %
                                                             grid_levels)));
  }
  return x;
}

std::vector<double> with(std::size_t at, double v) {
  std::vector<double> x = grid();
  x[at] = v;
  return x;
}

std::vector<double> scaled(double by) {
  std::vector<double> x = grid();
  for (double& v : x) {
    v *= by;
  }
  return x;
}

std::vector<double> row_set(std::size_t row, std::vector<double> values) {
  std::vector<double> x = grid();
  for (std::size_t j = 0; j < values.size(); ++j) {
    x[(row * cols) + j] = values[j];
  }
  return x;
}

template <typename T>
std::vector<T> as(const std::vector<double>& v) {
  return {v.begin(), v.end()};
}

struct metered {
  std::string message;
  int64_t peak;
};

template <typename T>
metered fitted(const resources& res, const std::vector<double>& x,
               int32_t metric, double p,
               const std::vector<int64_t>& shape = {rows, cols}) {
  const filled<T> view(res, as<T>(x), shape);
  record out(res);
  const allocation_meter meter;
  const int status =
      cuml_neighbors_fit(res.handle, view.view(), &out.r, metric, p);
  const int64_t peak = meter.peak();
  if (status != RR_OK) {
    expect_untouched(out);
  }
  return {outcome(status), peak};
}

template <typename T>
metered searched(const resources& res, const std::vector<double>& q, int32_t k,
                 int32_t metric, double p) {
  const filled<float> x(res, as<float>(grid()), {rows, cols});
  const filled<T> view(res, as<T>(q), {rows, cols});
  record out(res);
  const allocation_meter meter;
  const int status =
      cuml_neighbors_kneighbors(res.handle, x.view(), view.view(), &out.r, k,
                                metric, p, CUML_NEIGHBORS_LAYOUT_MATRICES);
  const int64_t peak = meter.peak();
  if (status != RR_OK) {
    expect_untouched(out);
  }
  return {outcome(status), peak};
}

struct refusal {
  std::vector<double> x;
  int32_t metric;
  double p;
  std::string prefix;
};

std::vector<refusal> refusals() {
  const double overflowing = 1e19;
  const double underflowing = 1e-25;
  const std::vector<double> constant{1.5, 1.5, 1.5};
  const std::vector<double> negative{0.5, -0.25, 0.75};
  const double tenfold = 10;
  const double steep = 30.0;
  const int32_t first_gap = 4;
  const int32_t second_gap = 11;
  const int32_t past_last = 19;
  return {
      {with(0, nan), CUML_NEIGHBORS_METRIC_EUCLIDEAN, 0.0,
       "X: row 0, column 0: expected a finite value, got nan"},
      {with(4, inf), CUML_NEIGHBORS_METRIC_EUCLIDEAN, 0.0,
       "X: row 1, column 1: expected a finite value, got inf"},
      {scaled(overflowing), CUML_NEIGHBORS_METRIC_EUCLIDEAN, 0.0,
       "X: row 0: expected a squared norm of at most"},
      {row_set(3, {0.0, 0.0, 0.0}), CUML_NEIGHBORS_METRIC_COSINE, 0.0,
       "X: row 3: expected a squared norm of at least"},
      {scaled(underflowing), CUML_NEIGHBORS_METRIC_COSINE, 0.0,
       "X: row 0: expected a squared norm of at least"},
      {row_set(2, constant), CUML_NEIGHBORS_METRIC_CORRELATION, 0.0,
       "X: row 2: expected a row that is not constant under correlation"},
      {row_set(1, negative), CUML_NEIGHBORS_METRIC_JENSENSHANNON, 0.0,
       "X: row 1, column 1: expected a nonnegative value under jensenshannon, "
       "got -0.25"},
      {scaled(tenfold), CUML_NEIGHBORS_METRIC_MINKOWSKI, steep,
       "X: the sum of |x − y|^p can overflow float32"},
      {grid(), first_gap, 0.0, "metric: expected a distance code"},
      {grid(), second_gap, 0.0, "metric: expected a distance code"},
      {grid(), past_last, 0.0, "metric: expected a distance code"},
  };
}

template <typename T>
void expect_refused_quietly(const resources& res) {
  for (const refusal& r : refusals()) {
    const metered fit = fitted<T>(res, r.x, r.metric, r.p);
    EXPECT_EQ(fit.message.substr(0, r.prefix.size()), r.prefix) << fit.message;
    EXPECT_LT(fit.peak, quiet_peak) << r.prefix;
    const metered search = searched<T>(res, r.x, 2, r.metric, r.p);
    EXPECT_EQ(search.message.substr(0, r.prefix.size()), r.prefix)
        << search.message;
    EXPECT_LT(search.peak, quiet_peak) << r.prefix;
  }
}

TEST(Refusal, EveryScanFiresBeforeCuvsAllocatesFloat32) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  expect_refused_quietly<float>(res);
}

TEST(Refusal, EveryScanFiresBeforeCuvsAllocatesFloat64) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  expect_refused_quietly<double>(res);
  EXPECT_EQ(
      fitted<double>(res, with(0, 1e300), CUML_NEIGHBORS_METRIC_MANHATTAN, 0.0)
          .message.substr(0, 43),
      "X: row 0: expected a squared norm of at mos");
}

TEST(Refusal, CountsBeyondTheFittedRowsAndColumnMismatches) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  EXPECT_EQ(
      searched<float>(res, grid(), 0, CUML_NEIGHBORS_METRIC_EUCLIDEAN, 0.0)
          .message,
      "n-neighbors: expected at least 1 neighbour, got 0");
  EXPECT_EQ(searched<float>(res, grid(), rows + 1,
                            CUML_NEIGHBORS_METRIC_EUCLIDEAN, 0.0)
                .message,
            "n-neighbors: expected at most 6, got 7");
  const filled<float> x(res, as<float>(grid()), {rows, cols});
  record out(res);
  EXPECT_EQ(outcome(cuml_neighbors_kneighbors(res.handle, x.view(), nullptr,
                                              &out.r, rows, 1, 0.0,
                                              CUML_NEIGHBORS_LAYOUT_MATRICES)),
            "n-neighbors: expected at most 5, got 6");
  expect_untouched(out);
  const filled<float> narrow(res, std::vector<float>(rows * 2, 1.0F),
                             {rows, 2});
  EXPECT_EQ(outcome(cuml_neighbors_kneighbors(res.handle, x.view(),
                                              narrow.view(), &out.r, 2, 1, 0.0,
                                              CUML_NEIGHBORS_LAYOUT_MATRICES)),
            "X: expected 3 columns, got 2");
  expect_untouched(out);
}

TEST(Refusal, AnAcceptedSearchDepositsDistancesAndIndices) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const filled<float> x(res, as<float>(grid()), {rows, cols});
  record out(res);
  ASSERT_EQ(cuml_neighbors_kneighbors(res.handle, x.view(), nullptr, &out.r, 2,
                                      CUML_NEIGHBORS_METRIC_MANHATTAN, 0.0,
                                      CUML_NEIGHBORS_LAYOUT_MATRICES),
            RR_OK)
      << cuml_neighbors_last_error();
  EXPECT_EQ(out.r.count, 2);
  for (int64_t i = 0; i < rows; ++i) {
    const std::vector<int64_t> indices = out.read<int64_t>(1);
    EXPECT_NE(indices[static_cast<std::size_t>(i * 2)], i);
    EXPECT_NE(indices[static_cast<std::size_t>((i * 2) + 1)], i);
  }
}

std::string forged(const resources& res, const std::vector<double>& fitted_rows,
                   int64_t d, const std::vector<double>& query, int32_t metric,
                   double p) {
  const auto n = static_cast<int64_t>(fitted_rows.size()) / d;
  const filled<float> x(res, as<float>(fitted_rows), {n, d});
  const auto m = static_cast<int64_t>(query.size()) / d;
  const filled<float> q(res, as<float>(query), {std::max<int64_t>(m, 1), d});
  record out(res);
  const int status = cuml_neighbors_kneighbors(
      res.handle, x.view(), query.empty() ? nullptr : q.view(), &out.r, 2,
      metric, p, CUML_NEIGHBORS_LAYOUT_MATRICES);
  if (status != RR_OK) {
    expect_untouched(out);
  }
  return outcome(status);
}

constexpr std::string_view minkowski_p_refused =
    "p: expected a real from 1 to 3.4028234663852886e+38 under minkowski, "
    "got ";

void expect_p_refused(const resources& res, double p) {
  const std::string prefix(minkowski_p_refused);
  const std::string fit =
      fitted<float>(res, grid(), CUML_NEIGHBORS_METRIC_MINKOWSKI, p).message;
  EXPECT_EQ(fit.substr(0, prefix.size()), prefix) << fit;
  const std::string search =
      searched<float>(res, grid(), 2, CUML_NEIGHBORS_METRIC_MINKOWSKI, p)
          .message;
  EXPECT_EQ(search.substr(0, prefix.size()), prefix) << search;
  const std::string self =
      forged(res, grid(), cols, {}, CUML_NEIGHBORS_METRIC_MINKOWSKI, p);
  EXPECT_EQ(self.substr(0, prefix.size()), prefix) << self;
}

TEST(Refusal, AMinkowskiPOutsideOneToFltMaxIsRefusedAtBothEntries) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const double half = 0.5;
  const double beyond_float = 1e300;
  for (const double p : {0.0, half, -1.0, nan, inf, -inf, beyond_float}) {
    expect_p_refused(res, p);
  }
  EXPECT_EQ(
      fitted<float>(res, grid(), CUML_NEIGHBORS_METRIC_MINKOWSKI, nan).message,
      std::string(minkowski_p_refused) + "nan");
  EXPECT_EQ(
      fitted<float>(res, grid(), CUML_NEIGHBORS_METRIC_MINKOWSKI, beyond_float)
          .message,
      std::string(minkowski_p_refused) + "1e+300");
}

TEST(Refusal, AnyPIsAcceptedUnderAnotherMetric) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const double beyond_float = 1e300;
  for (const double p : {nan, beyond_float}) {
    EXPECT_EQ(
        fitted<float>(res, grid(), CUML_NEIGHBORS_METRIC_EUCLIDEAN, p).message,
        "accepted");
    EXPECT_EQ(
        searched<float>(res, grid(), 2, CUML_NEIGHBORS_METRIC_EUCLIDEAN, p)
            .message,
        "accepted");
    EXPECT_EQ(forged(res, grid(), cols, {}, CUML_NEIGHBORS_METRIC_EUCLIDEAN, p),
              "accepted");
  }
}

TEST(Refusal, AResultTooNarrowForHaversineOrCorrelationIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  EXPECT_EQ(forged(res, grid(), cols, {}, CUML_NEIGHBORS_METRIC_HAVERSINE, 0.0),
            "metric 'haversine: result: expected 2 columns (latitude and "
            "longitude in radians), got 3");
  EXPECT_EQ(
      forged(res, grid(), cols, grid(), CUML_NEIGHBORS_METRIC_HAVERSINE, 0.0),
      "metric 'haversine: result: expected 2 columns (latitude and longitude "
      "in radians), got 3");
  EXPECT_EQ(forged(res, grid(), 1, {}, CUML_NEIGHBORS_METRIC_CORRELATION, 0.0),
            "metric 'correlation: result: expected at least 2 columns, got 1");
}

template <typename T>
void expect_narrow_x_refused_at_fit(const resources& res) {
  EXPECT_EQ(
      fitted<T>(res, grid(), CUML_NEIGHBORS_METRIC_HAVERSINE, 0.0).message,
      "metric 'haversine: X: expected 2 columns (latitude and longitude in "
      "radians), got 3");
  EXPECT_EQ(fitted<T>(res, grid(), CUML_NEIGHBORS_METRIC_CORRELATION, 0.0,
                      {rows * cols, 1})
                .message,
            "metric 'correlation: X: expected at least 2 columns, got 1");
}

TEST(Refusal, AnXTooNarrowForHaversineOrCorrelationIsRefusedAtFit) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  expect_narrow_x_refused_at_fit<float>(res);
  expect_narrow_x_refused_at_fit<double>(res);
}

TEST(Refusal, TheFittedRowsAreScannedForTheMetricInBothModes) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const std::vector<double> constant{1.5, 1.5, 1.5};
  const std::vector<double> negative{0.5, -0.25, 0.75};
  const double tenfold = 10;
  const double steep = 60.0;
  const double overflowing = 1e19;
  const std::vector<double> unknown{nan, 0.5, 0.75};
  const std::vector<refusal> fitted_refusals{
      {row_set(0, unknown), CUML_NEIGHBORS_METRIC_EUCLIDEAN, 0.0,
       "result: row 0, column 0: expected a finite value, got nan"},
      {row_set(0, {overflowing, 0.5, 0.75}), CUML_NEIGHBORS_METRIC_EUCLIDEAN,
       0.0, "result: row 0: expected a squared norm of at most"},
      {row_set(0, unknown), CUML_NEIGHBORS_METRIC_JENSENSHANNON, 0.0,
       "result: row 0, column 0: expected a finite value, got nan"},
      {row_set(3, {0.0, 0.0, 0.0}), CUML_NEIGHBORS_METRIC_COSINE, 0.0,
       "result: row 3: expected a squared norm of at least"},
      {row_set(2, constant), CUML_NEIGHBORS_METRIC_CORRELATION, 0.0,
       "result: row 2: expected a row that is not constant under correlation"},
      {row_set(1, negative), CUML_NEIGHBORS_METRIC_JENSENSHANNON, 0.0,
       "result: row 1, column 1: expected a nonnegative value under "
       "jensenshannon"},
      {scaled(tenfold), CUML_NEIGHBORS_METRIC_MINKOWSKI, steep,
       "result: the sum of |x − y|^p can overflow float32"},
  };
  for (const refusal& r : fitted_refusals) {
    const std::string self = forged(res, r.x, cols, {}, r.metric, r.p);
    EXPECT_EQ(self.substr(0, r.prefix.size()), r.prefix) << self;
    const std::string query = forged(res, r.x, cols, grid(), r.metric, r.p);
    EXPECT_EQ(query.substr(0, r.prefix.size()), r.prefix) << query;
  }
}

enum class site : std::uint8_t { fit, self, query };

int64_t allocations_at(const resources& res, site at, double p) {
  const filled<float> x(res, as<float>(grid()), {rows, cols});
  record out(res);
  const allocation_meter meter;
  const int32_t metric = CUML_NEIGHBORS_METRIC_MINKOWSKI;
  const int status =
      at == site::fit
          ? cuml_neighbors_fit(res.handle, x.view(), &out.r, metric, p)
          : cuml_neighbors_kneighbors(
                res.handle, x.view(), at == site::self ? nullptr : x.view(),
                &out.r, 2, metric, p, CUML_NEIGHBORS_LAYOUT_MATRICES);
  EXPECT_EQ(outcome(status), "accepted");
  return meter.allocations();
}

TEST(Refusal, OnlyAMinkowskiPAboveTwoScansForTheLargestMagnitude) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const double gentle = 1.5;
  const double cubic = 3.0;
  const auto scans = [&](site at) {
    return allocations_at(res, at, cubic) - allocations_at(res, at, gentle);
  };
  const int64_t one = scans(site::fit);
  EXPECT_GT(one, 0);
  EXPECT_EQ(scans(site::self), one);
  const int64_t fitted_and_query = 2 * one;
  EXPECT_EQ(scans(site::query), fitted_and_query);
}

TEST(Refusal, AStridedViewInHostMemoryIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const filled<float> x(res, as<float>(grid()), {rows, cols});
  rr_view host = shaped(*x.view(), {rows, cols}, true);
  host.memory = RR_MEMORY_HOST;
  record out(res);
  EXPECT_EQ(outcome(cuml_neighbors_fit(res.handle, &host, &out.r,
                                       CUML_NEIGHBORS_METRIC_EUCLIDEAN, 0.0)),
            "X: not a view bound to device memory");
  expect_untouched(out);
  EXPECT_EQ(
      outcome(cuml_neighbors_kneighbors(res.handle, x.view(), &host, &out.r, 2,
                                        CUML_NEIGHBORS_METRIC_EUCLIDEAN, 0.0,
                                        CUML_NEIGHBORS_LAYOUT_MATRICES)),
      "X: not a view bound to device memory");
  expect_untouched(out);
}

}  // namespace
}  // namespace cumlrkt::test
