#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "cumlrkt/neighbors.h"
#include "neighbors_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int64_t fitted_rows = 64;
constexpr int64_t width = 2;
constexpr int32_t k = 3;
constexpr double minkowski_p = 3.0;
constexpr int64_t wide_rows = 4096;
constexpr int64_t wide_width = 64;
constexpr int64_t query_salt = 5;

struct extents {
  int64_t n;
  int64_t d;
};

std::vector<float> stepped(extents e, int64_t salt) {
  constexpr float base = 0.125F;
  constexpr float step = 0.0625F;
  constexpr int64_t stride = 7;
  constexpr int64_t levels = 13;
  std::vector<float> x;
  x.reserve(static_cast<std::size_t>(e.n * e.d));
  for (int64_t i = 0; i < e.n * e.d; ++i) {
    x.push_back(base +
                (step * static_cast<float>(((i + salt) * stride) % levels)));
  }
  return x;
}

std::vector<uint32_t> bits(const std::vector<float>& v) {
  std::vector<uint32_t> out(v.size());
  std::memcpy(out.data(), v.data(), v.size() * sizeof(float));
  return out;
}

struct found {
  std::vector<float> distances;
  std::vector<int64_t> indices;
};

found search(const resources& res, const rr_view* x, const rr_view* q,
             int32_t metric, double p) {
  record out(res);
  EXPECT_EQ(cuml_neighbors_kneighbors(res.handle, x, q, &out.r, k, metric, p,
                                      CUML_NEIGHBORS_LAYOUT_MATRICES),
            RR_OK)
      << cuml_neighbors_last_error();
  return {out.read<float>(0), out.read<int64_t>(1)};
}

TEST(Query, AFloat32RowMajorQueryIsSearchedUnchangedUnderEveryMetric) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const std::vector<float> x_host = stepped({fitted_rows, width}, 0);
  const std::vector<float> q_host = stepped({fitted_rows, width}, query_salt);
  const filled<float> x(res, x_host, {fitted_rows, width});
  const filled<float> q(res, q_host, {fitted_rows, width});
  std::vector<float> q_columns(q_host.size());
  for (int64_t i = 0; i < fitted_rows; ++i) {
    for (int64_t j = 0; j < width; ++j) {
      q_columns[static_cast<std::size_t>((j * fitted_rows) + i)] =
          q_host[static_cast<std::size_t>((i * width) + j)];
    }
  }
  const filled<float> c(res, q_columns, {fitted_rows, width});
  const rr_view strided = shaped(*c.view(), {fitted_rows, width}, true);
  for (const int32_t metric :
       {CUML_NEIGHBORS_METRIC_SQEUCLIDEAN, CUML_NEIGHBORS_METRIC_EUCLIDEAN,
        CUML_NEIGHBORS_METRIC_COSINE, CUML_NEIGHBORS_METRIC_MANHATTAN,
        CUML_NEIGHBORS_METRIC_INNER_PRODUCT, CUML_NEIGHBORS_METRIC_CHEBYSHEV,
        CUML_NEIGHBORS_METRIC_CANBERRA, CUML_NEIGHBORS_METRIC_MINKOWSKI,
        CUML_NEIGHBORS_METRIC_CORRELATION, CUML_NEIGHBORS_METRIC_HAVERSINE,
        CUML_NEIGHBORS_METRIC_JENSENSHANNON}) {
    const found direct = search(res, x.view(), q.view(), metric, minkowski_p);
    const found copied = search(res, x.view(), &strided, metric, minkowski_p);
    EXPECT_EQ(bits(read_back(static_cast<const float*>(q.view()->data),
                             q_host.size())),
              bits(q_host))
        << metric;
    EXPECT_EQ(bits(direct.distances), bits(copied.distances)) << metric;
    EXPECT_EQ(direct.indices, copied.indices) << metric;
  }
}

TEST(Query, AFloat32RowMajorQueryIsNotCopied) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const std::vector<float> x_host = stepped({fitted_rows, wide_width}, 0);
  const std::vector<float> q_host =
      stepped({wide_rows, wide_width}, query_salt);
  const filled<float> x(res, x_host, {fitted_rows, wide_width});
  const filled<float> single(res, q_host, {wide_rows, wide_width});
  const filled<double> twice(res,
                             std::vector<double>(q_host.begin(), q_host.end()),
                             {wide_rows, wide_width});
  const auto peak_of = [&](const rr_view* q) {
    const allocation_meter meter;
    search(res, x.view(), q, CUML_NEIGHBORS_METRIC_MANHATTAN, 0.0);
    return meter.peak();
  };
  const int64_t float32_peak = peak_of(single.view());
  const int64_t float64_peak = peak_of(twice.view());
  EXPECT_GE(float64_peak - float32_peak,
            wide_rows * wide_width * static_cast<int64_t>(sizeof(float)));
}

}  // namespace
}  // namespace cumlrkt::test
