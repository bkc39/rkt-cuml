#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cuml/neighbors/knn.hpp>
#include <limits>
#include <string>
#include <vector>

#include "../src/approximate.hpp"
#include "../src/radius_device.hpp"
#include "cumlrkt/neighbors.h"
#include "index_fixture.hpp"
#include "neighbors_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int column_bits = 32;
constexpr float search_radius = 0.2F;
constexpr float search_slack = 0.01F;
constexpr int64_t narrow_budget = 7;
constexpr int64_t wide_budget = 64;
constexpr uint32_t batch_seed = 7U;
constexpr uint32_t order_seed = 11U;

struct host_graph {
  std::vector<int64_t> counts;
  std::vector<int64_t> keys;
  std::vector<float> data;
};

struct radius_case {
  std::vector<float> q;
  std::vector<float> x;
  int64_t d;
  float r;
  bool self;
  bool distance;
};

// The rule of neighbors.h, one IEEE operation per statement.
host_graph emulated(const radius_case& rc) {
  const auto& [q, x, d, r, self, distance] = rc;
  const auto m = static_cast<int64_t>(q.size()) / d;
  const auto n = static_cast<int64_t>(x.size()) / d;
  const float e2 = r * r;
  host_graph g;
  for (int64_t i = 0; i < m; ++i) {
    int64_t held = 0;
    for (int64_t j = 0; j < n; ++j) {
      float s = 0.0F;
      for (int64_t c = 0; c < d; ++c) {
        const float diff = q[(i * d) + c] - x[(j * d) + c];
        const float square = diff * diff;
        s = s + square;
      }
      if ((self && i == j) || !(s <= e2)) {
        continue;
      }
      ++held;
      g.keys.push_back((i << column_bits) | j);
      g.data.push_back(distance ? std::sqrt(s) : 1.0F);
    }
    g.counts.push_back(held);
  }
  return g;
}

host_graph filtered(const radius_case& rc) {
  const auto& [q, x, d, r, self, distance] = rc;
  const auto m = static_cast<int64_t>(q.size()) / d;
  const auto n = static_cast<int64_t>(x.size()) / d;
  std::vector<int64_t> indptr;
  std::vector<int64_t> candidates;
  for (int64_t i = 0; i <= m; ++i) {
    indptr.push_back(i * n);
  }
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      candidates.push_back(j);
    }
  }
  const auto dq = on_device(q);
  const auto dx = on_device(x);
  const auto dp = on_device(indptr);
  const auto dc = on_device(candidates);
  const rmm::cuda_stream_view stream = rmm::cuda_stream_default;
  const neighbors::radius_pairs p{.query = dq.data(),
                                  .x = dx.data(),
                                  .d = d,
                                  .first_row = 0,
                                  .self = self,
                                  .e2 = r * r};
  rmm::device_uvector<int64_t> offsets(static_cast<std::size_t>(m + 1), stream);
  neighbors::kept_counts(p, dp.data(), dc.data(), m, offsets.data(), stream);
  host_graph g;
  g.counts = read_back(offsets.data(), static_cast<std::size_t>(m));
  const int64_t nnz = neighbors::kept_offsets(offsets.data(), m, stream);
  rmm::device_uvector<int64_t> keys(static_cast<std::size_t>(nnz), stream);
  rmm::device_uvector<float> data(static_cast<std::size_t>(nnz), stream);
  neighbors::kept_fill(p, dp.data(), dc.data(), m,
                       {.offsets = offsets.data(),
                        .keys = keys.data(),
                        .data = data.data(),
                        .distance = distance},
                       stream);
  g.keys = read_back(keys.data(), keys.size());
  g.data = read_back(data.data(), data.size());
  return g;
}

void expect_same(const host_graph& got, const host_graph& want) {
  EXPECT_EQ(got.counts, want.counts);
  EXPECT_EQ(got.keys, want.keys);
  ASSERT_EQ(got.data.size(), want.data.size());
  for (std::size_t e = 0; e < got.data.size(); ++e) {
    EXPECT_EQ(std::bit_cast<uint32_t>(got.data[e]),
              std::bit_cast<uint32_t>(want.data[e]))
        << "entry " << e;
  }
}

TEST(Radius, PruningAllowance) {
  EXPECT_EQ(neighbors::pruning_allowance(0.0, 2, 1.0F),
            std::nextafter(0x1p-20F, 1.0F));
  const double gamma4 = (4 * 0x1p-24) / (1 - (4 * 0x1p-24));
  const double want = (((4 * std::sqrt(gamma4)) + 0x1p-19) * 1000.0) + 0x1p-70;
  const float got = neighbors::pruning_allowance(1000.0, 1, 0.0F);
  EXPECT_GE(static_cast<double>(got), want);
  EXPECT_LT(static_cast<double>(std::nextafter(got, 0.0F)), want);
  EXPECT_EQ(neighbors::searched_radius(1.0F, 0x1p-30F),
            std::nextafter(1.0F, 2.0F));
}

TEST(Radius, SubnormalAllowance) {
  for (const float r : {0x1p-140F, 0x1p-149F, 0x1p-72F}) {
    EXPECT_GE(neighbors::pruning_allowance(0.0, 3, r), 0x1p-70F) << r;
  }
}

TEST(Radius, Sentinel) {
  const float least = std::nextafter(neighbors::padded_radius_bound, 4e9F);
  EXPECT_TRUE(neighbors::reaches_padding(least));
  EXPECT_FALSE(neighbors::reaches_padding(neighbors::padded_radius_bound));
  EXPECT_TRUE(
      neighbors::reaches_padding(std::numeric_limits<float>::infinity()));
}

TEST(Radius, FilterBitwise) {
  CUMLRKT_REQUIRE_GPU();
  const std::vector<float> x{0.0F,    0.0F,    1.0F,    0.0F,    0.0F,
                             1.0F,    1.0F,    1.0F,    1e-30F,  2e-30F,
                             0.3F,    0.4F,    0.6F,    0.8F,    -0.6F,
                             0.8F,    1e-20F,  0.0F,    0.75F,   0.25F};
  const std::vector<float> q{0.0F, 0.0F, 0.5F, 0.5F, 1e-30F, 0.0F, 0.3F, 0.4F};
  for (const float r : {1.0F, 0.5F, 1.4142135F, 1e-25F}) {
    for (const bool distance : {false, true}) {
      const radius_case rc{q, x, 2, r, false, distance};
      expect_same(filtered(rc), emulated(rc));
    }
  }
}

TEST(Radius, SelfDrop) {
  CUMLRKT_REQUIRE_GPU();
  const std::vector<float> x{0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 3.0F, 3.0F};
  const radius_case rc{x, x, 2, 1.0F, true, false};
  const host_graph got = filtered(rc);
  expect_same(got, emulated(rc));
  EXPECT_EQ(got.counts, (std::vector<int64_t>{2, 2, 2, 0}));
}

TEST(Radius, BatchBounds) {
  EXPECT_EQ(neighbors::candidate_batches({0, 3, 20, 22, 25, 26}, 7),
            (std::vector<int64_t>{0, 1, 2, 5}));
  EXPECT_EQ(neighbors::candidate_batches({0, 0, 0}, 7),
            (std::vector<int64_t>{0, 2}));
}

struct listed_graph {
  std::vector<int32_t> indptr;
  std::vector<int32_t> indices;
  std::vector<float> data;
};

listed_graph graph_at(const raft::handle_t& h, std::uintptr_t index,
                      const rmm::device_uvector<float>& x, int64_t n,
                      bool self, int64_t budget) {
  const float r = search_radius;
  const neighbors::graph_parts g = neighbors::radius_graph_of(
      h, index,
      {.x = x.data(),
       .n = n,
       .d = 2,
       .query = self ? x.data() : x.data() + 2,
       .m = self ? n : n - 1,
       .self = self,
       .searched = neighbors::searched_radius(r, search_slack),
       .e2 = r * r,
       .distance = true,
       .budget = budget});
  return {read_back(g.indptr.data(), g.indptr.size()),
          read_back(g.indices.data(), g.indices.size()),
          read_back(g.data.data(), g.data.size())};
}

std::vector<int64_t> candidate_indptr(const raft::handle_t& h,
                                      std::uintptr_t index,
                                      const rmm::device_uvector<float>& x,
                                      int64_t n, bool self) {
  const int64_t m = self ? n : n - 1;
  auto counted = on_device(std::vector<int64_t>(m + 1, 0));
  ML::rbc_radius_neighbors_graph(h, index, self ? x.data() : x.data() + 2, m,
                                 2,
                                 neighbors::searched_radius(search_radius,
                                                            search_slack),
                                 counted.data());
  h.sync_stream();
  return read_back(counted.data(), counted.size());
}

bool has_wide_batch(const std::vector<int64_t>& bounds) {
  for (std::size_t b = 0; b + 1 < bounds.size(); ++b) {
    if (bounds[b + 1] - bounds[b] >= 2) {
      return true;
    }
  }
  return false;
}

void expect_batches_agree(const raft::handle_t& h, std::uintptr_t index,
                          const rmm::device_uvector<float>& x, int64_t n,
                          bool self) {
  const listed_graph whole =
      graph_at(h, index, x, n, self, neighbors::most_radius_candidates);
  for (const int64_t budget : {narrow_budget, wide_budget}) {
    const listed_graph batched = graph_at(h, index, x, n, self, budget);
    EXPECT_EQ(batched.indptr, whole.indptr) << budget;
    EXPECT_EQ(batched.indices, whole.indices) << budget;
    EXPECT_EQ(batched.data, whole.data) << budget;
  }
  EXPECT_GT(whole.indices.size(), static_cast<std::size_t>(wide_budget));
}

void expect_wide_batches(const raft::handle_t& h, std::uintptr_t index,
                         const rmm::device_uvector<float>& x, int64_t n,
                         bool self) {
  const std::vector<int64_t> bounds = neighbors::candidate_batches(
      candidate_indptr(h, index, x, n, self), wide_budget);
  EXPECT_GT(bounds.size(), 3U);
  EXPECT_TRUE(has_wide_batch(bounds));
}

TEST(Radius, BatchesAgree) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const raft::handle_t& h = handle_of(res);
  constexpr int64_t n = 300;
  auto x = on_device(lcg_rows(n, 2, batch_seed));
  const neighbors::rbc_index index =
      neighbors::built_rbc(h, {x.data(), n, 2}, CUML_NEIGHBORS_METRIC_EUCLIDEAN);
  for (const bool self : {false, true}) {
    expect_batches_agree(h, index.get(), x, n, self);
    expect_wide_batches(h, index.get(), x, n, self);
  }
}

TEST(Radius, RowsAscending) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const raft::handle_t& h = handle_of(res);
  constexpr int64_t n = 400;
  auto x = on_device(lcg_rows(n, 2, order_seed));
  const neighbors::rbc_index index =
      neighbors::built_rbc(h, {x.data(), n, 2}, CUML_NEIGHBORS_METRIC_EUCLIDEAN);
  const listed_graph g = graph_at(h, index.get(), x, n, false, narrow_budget);
  for (std::size_t i = 0; i + 1 < g.indptr.size(); ++i) {
    for (int32_t e = g.indptr[i] + 1; e < g.indptr[i + 1]; ++e) {
      EXPECT_LT(g.indices[e - 1], g.indices[e]) << "row " << i;
    }
  }
}

TEST(Radius, NnzLimit) {
  EXPECT_NO_THROW(neighbors::require_graph_entries(2147483647));
  EXPECT_EQ(refusal_of([] { neighbors::require_graph_entries(2147483648); }),
            "radius: the graph would hold 2147483648 entries, more than "
            "2147483647; lower #:radius");
}

TEST(Radius, RefusalsBeforeTheSearch) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const filled<float> x(res, {0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 1.0F}, {3, 2});
  record out(res);
  const auto refused = [&](int32_t metric, double radius, int32_t layout) {
    const int status =
        cuml_neighbors_radius_graph(res.handle, x.view(), nullptr, nullptr,
                                    &out.r, metric, radius, layout,
                                    CUML_NEIGHBORS_ALGORITHM_BRUTE);
    return status == 0 ? std::string("accepted")
                       : std::string(cuml_neighbors_last_error());
  };
  EXPECT_EQ(refused(1, 1.0, 0),
            "layout: expected 1 (connectivity) or 2 (distance), got 0");
  EXPECT_EQ(refused(3, 1.0, 1),
            "metric: expected 1 (euclidean) for a radius search, got 3");
  for (const double r : {0.0, -1.0, std::nan(""), 1e39, 1e-50}) {
    EXPECT_EQ(refused(1, r, 1).rfind("radius: expected a positive finite real "
                                     "whose float32 rounding is positive and "
                                     "finite, got ",
                                     0),
              0U)
        << r;
  }
  EXPECT_EQ(refused(1, 3.1e9, 1).rfind(
                "radius: 3.1e+09 plus the ball cover's rounding allowance ",
                0),
            0U);
  expect_untouched(out);
}

}  // namespace
}  // namespace cumlrkt::test
