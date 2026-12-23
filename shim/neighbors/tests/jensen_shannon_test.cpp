#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <vector>

#include "cumlrkt/neighbors.h"
#include "neighbors_fixture.hpp"

namespace cumlrkt::test {
namespace {

std::vector<float> floats(std::initializer_list<uint32_t> bits) {
  std::vector<float> out;
  out.reserve(bits.size());
  for (const uint32_t b : bits) {
    out.push_back(std::bit_cast<float>(b));
  }
  return out;
}

struct found {
  std::vector<float> distances;
  std::vector<int64_t> indices;
};

found near_identical_pairs(const resources& res) {
  const std::vector<float> x = floats({0x3f1b1e63, 0, 0x3ec9c33a,  //
                                       0x3f3c3127, 0x3e879db2, 0});
  const std::vector<float> q = floats({0x3f1b1fc7, 0, 0x3ec9c072,  //
                                       0x3f3c22d9, 0x3e87ba4d, 0});
  const filled<float> fx(res, x, {2, 3});
  record fit(res);
  EXPECT_EQ(cuml_neighbors_fit(res.handle, fx.view(), &fit.r,
                               CUML_NEIGHBORS_METRIC_JENSENSHANNON, 2.0),
            RR_OK)
      << cuml_neighbors_last_error();
  const filled<float> fq(res, q, {2, 3});
  record out(res);
  EXPECT_EQ(
      cuml_neighbors_kneighbors(res.handle, &fit.r.regions[0], fq.view(),
                                &out.r, 2, CUML_NEIGHBORS_METRIC_JENSENSHANNON,
                                2.0, CUML_NEIGHBORS_LAYOUT_MATRICES),
      RR_OK)
      << cuml_neighbors_last_error();
  return {out.read<float>(0), out.read<int64_t>(1)};
}

TEST(JensenShannon, NearIdenticalRowsAreNeverNaN) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const found got = near_identical_pairs(res);
  EXPECT_FALSE(std::ranges::any_of(got.distances,
                                   [](float v) { return std::isnan(v); }));
  EXPECT_EQ(got.indices, (std::vector<int64_t>{0, 1, 1, 0}));
  EXPECT_LE(got.distances[0], 1e-4F);
  EXPECT_LE(got.distances[2], 1e-4F);
}

}  // namespace
}  // namespace cumlrkt::test
