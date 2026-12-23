#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "../src/neighbors_model.hpp"
#include "index_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int64_t most_width = neighbors::most_rbc_width;
constexpr int64_t n = (most_width + 1) * (most_width + 1);
constexpr int64_t d = 2;
constexpr int64_t m = 20;

TEST(RbcWidth, RbcServesWidthsUpToTheRootOfNAnd1024) {
  constexpr int64_t small = 100;
  constexpr int64_t root = 10;
  EXPECT_TRUE(neighbors::rbc_serves(small, root));
  EXPECT_FALSE(neighbors::rbc_serves(small, root + 1));
  EXPECT_TRUE(neighbors::rbc_serves(n, most_width));
  EXPECT_FALSE(neighbors::rbc_serves(n, most_width + 1));
  EXPECT_FALSE(neighbors::rbc_serves(n * 4, most_width + 1));
}

struct found {
  std::vector<float> distances;
  std::vector<int64_t> indices;
};

found search(const resources& res, const rr_view* x, const rr_view* model,
             const rr_view* q, int64_t k, int32_t algorithm) {
  record out(res);
  EXPECT_EQ(cuml_neighbors_kneighbors(
                res.handle, x, model, q, &out.r, static_cast<int32_t>(k),
                CUML_NEIGHBORS_METRIC_EUCLIDEAN, 0.0,
                CUML_NEIGHBORS_LAYOUT_MATRICES, algorithm),
            RR_OK)
      << cuml_neighbors_last_error();
  if (out.r.state != RR_DEPOSIT_FILLED) {
    return {};
  }
  return {out.read<float>(0), out.read<int64_t>(1)};
}

std::size_t at(int64_t row, int64_t column, int64_t width) {
  return static_cast<std::size_t>((row * width) + column);
}

std::vector<std::pair<float, int64_t>> inner_pairs(const found& f, int64_t row,
                                                   int64_t k) {
  const float last = f.distances[at(row, k - 1, k)];
  std::vector<std::pair<float, int64_t>> pairs;
  for (int64_t j = 0; j < k; ++j) {
    if (f.distances[at(row, j, k)] < last) {
      pairs.emplace_back(f.distances[at(row, j, k)], f.indices[at(row, j, k)]);
    }
  }
  std::ranges::sort(pairs);
  return pairs;
}

void expect_tie_equal(const found& a, const found& b, int64_t k) {
  ASSERT_EQ(a.distances, b.distances) << "k " << k;
  for (int64_t row = 0; row < m; ++row) {
    EXPECT_EQ(inner_pairs(a, row, k), inner_pairs(b, row, k))
        << "k " << k << " row " << row;
  }
}

double squared(const std::vector<float>& rows, int64_t i) {
  double s = 0.0;
  for (int64_t c = 0; c < d; ++c) {
    const double v = rows[at(i, c, d)];
    s += v * v;
  }
  return s;
}

constexpr double u = 0x1p-24;
constexpr double slack = 4.0 * (d + 3);

double expanded_l2_bound(const std::vector<float>& x,
                         const std::vector<float>& q, int64_t row, int64_t i) {
  return slack * u * (squared(q, row) + squared(x, i));
}

void expect_row_expanded_l2(const found& f, const std::vector<float>& x,
                            const std::vector<float>& q, int64_t row,
                            int64_t k) {
  for (int64_t j = 0; j < k; ++j) {
    const int64_t i = f.indices[at(row, j, k)];
    ASSERT_TRUE(i >= 0 && i < n) << "row " << row << " index " << i;
    double exact = 0.0;
    for (int64_t c = 0; c < d; ++c) {
      const double delta = static_cast<double>(q[at(row, c, d)]) -
                           static_cast<double>(x[at(i, c, d)]);
      exact += delta * delta;
    }
    const double got = f.distances[at(row, j, k)];
    EXPECT_LE(std::abs((got * got) - exact), expanded_l2_bound(x, q, row, i))
        << "row " << row << " index " << i;
  }
}

void expect_expanded_l2(const found& f, const std::vector<float>& x,
                        const std::vector<float>& q, int64_t k) {
  ASSERT_EQ(f.indices.size(), static_cast<std::size_t>(m * k));
  for (int64_t row = 0; row < m; ++row) {
    expect_row_expanded_l2(f, x, q, row, k);
  }
}

void expect_kth_near(const found& f, const found& brute,
                     const std::vector<float>& x, const std::vector<float>& q,
                     int64_t k) {
  ASSERT_EQ(brute.indices.size(), static_cast<std::size_t>(m * k));
  for (int64_t row = 0; row < m; ++row) {
    const double got = f.distances[at(row, k - 1, k)];
    const double want = brute.distances[at(row, k - 1, k)];
    const int64_t i = f.indices[at(row, k - 1, k)];
    const int64_t j = brute.indices[at(row, k - 1, k)];
    EXPECT_LE(std::abs((got * got) - (want * want)),
              expanded_l2_bound(x, q, row, i) + expanded_l2_bound(x, q, row, j))
        << "row " << row;
  }
}

TEST(RbcWidth, RbcServesK1024AndSearchesK1025ByBruteForce) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const std::vector<float> host_x = lcg_rows(n, d, 11U);
  const std::vector<float> host_q = lcg_rows(m, d, 12U);
  const filled<float> x(res, host_x, {n, d});
  const filled<float> q(res, host_q, {m, d});
  record out(res);
  record model(res);
  int64_t opaque_bytes = 0;
  constexpr int32_t unused = 8;
  ASSERT_EQ(cuml_neighbors_fit(res.handle, x.view(), &out.r, &model.r,
                               CUML_NEIGHBORS_METRIC_EUCLIDEAN, 0.0,
                               CUML_NEIGHBORS_ALGORITHM_RBC, unused, unused, 0,
                               unused, &opaque_bytes),
            RR_OK)
      << cuml_neighbors_last_error();
  const rr_view* fitted = &out.r.regions[0];
  const rr_view* anchor = &model.r.regions[0];
  const found served = search(res, fitted, anchor, q.view(), most_width,
                              CUML_NEIGHBORS_ALGORITHM_RBC);
  expect_expanded_l2(served, host_x, host_q, most_width);
  expect_kth_near(served,
                  search(res, fitted, nullptr, q.view(), most_width,
                         CUML_NEIGHBORS_ALGORITHM_BRUTE),
                  host_x, host_q, most_width);
  expect_tie_equal(search(res, fitted, anchor, q.view(), most_width + 1,
                          CUML_NEIGHBORS_ALGORITHM_RBC),
                   search(res, fitted, nullptr, q.view(), most_width + 1,
                          CUML_NEIGHBORS_ALGORITHM_BRUTE),
                   most_width + 1);
}

}  // namespace
}  // namespace cumlrkt::test
