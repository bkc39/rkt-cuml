#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "../src/knn_device.hpp"
#include "index_fixture.hpp"

namespace cumlrkt::test {
namespace {

struct sorted_rows {
  std::vector<float> distances;
  std::vector<int64_t> indices;
};

void expect_row_sorted_in_pairs(const sorted_rows& out,
                                const std::vector<float>& d, int64_t r,
                                int64_t width) {
  const auto first = out.distances.begin() + (r * width);
  EXPECT_TRUE(std::is_sorted(first, first + width)) << "row " << r;
  for (int64_t c = 0; c < width; ++c) {
    const int64_t e = (r * width) + c;
    const int64_t from = out.indices[e];
    EXPECT_EQ(from / width, r);
    EXPECT_EQ(out.distances[e], d[from]);
  }
}

sorted_rows sorted(const std::vector<float>& distances,
                   const std::vector<int64_t>& indices, int64_t m,
                   int64_t width, bool descending) {
  auto d = on_device(distances);
  auto i = on_device(indices);
  neighbors::sort_rows(d.data(), i.data(), m, width, descending,
                       rmm::cuda_stream_default);
  return {read_back(d.data(), d.size()), read_back(i.data(), i.size())};
}

TEST(SortRows, OrdersEachRowKeepingTiesInPlace) {
  CUMLRKT_REQUIRE_GPU();
  const std::vector<float> d{3.0F, 1.0F, 2.0F, 1.0F, 0.5F,
                             9.0F, 9.0F, 4.0F, 9.0F, 7.0F};
  const std::vector<int64_t> i{10, 11, 12, 13, 14, 20, 21, 22, 23, 24};
  const sorted_rows up = sorted(d, i, 2, 5, false);
  EXPECT_EQ(up.distances, (std::vector<float>{0.5F, 1.0F, 1.0F, 2.0F, 3.0F,
                                              4.0F, 7.0F, 9.0F, 9.0F, 9.0F}));
  EXPECT_EQ(up.indices,
            (std::vector<int64_t>{14, 11, 13, 12, 10, 22, 24, 20, 21, 23}));
  const sorted_rows down = sorted(d, i, 2, 5, true);
  EXPECT_EQ(down.distances, (std::vector<float>{3.0F, 2.0F, 1.0F, 1.0F, 0.5F,
                                                9.0F, 9.0F, 9.0F, 7.0F, 4.0F}));
  EXPECT_EQ(down.indices,
            (std::vector<int64_t>{10, 12, 11, 13, 14, 20, 21, 23, 24, 22}));
}

TEST(SortRows, AWideRowIsSortedAndKeepsItsPairs) {
  CUMLRKT_REQUIRE_GPU();
  constexpr int64_t m = 3;
  constexpr int64_t width = 1000;
  const std::vector<float> d = lcg_rows(m, width, 7U);
  std::vector<int64_t> i(d.size());
  for (std::size_t e = 0; e < i.size(); ++e) {
    i[e] = static_cast<int64_t>(e);
  }
  const sorted_rows out = sorted(d, i, m, width, false);
  for (int64_t r = 0; r < m; ++r) {
    expect_row_sorted_in_pairs(out, d, r, width);
  }
}

}  // namespace
}  // namespace cumlrkt::test
