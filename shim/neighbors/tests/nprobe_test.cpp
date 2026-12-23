#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "index_fixture.hpp"

namespace cumlrkt::test {
namespace {

TEST(IvfFlatNprobe, EachSortedRowIsNonIncreasingInNprobe) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  constexpr int64_t n = 2000;
  constexpr int64_t d = 8;
  constexpr int64_t m = 50;
  constexpr int64_t k = 10;
  constexpr int32_t nlist = 8;
  constexpr uint32_t x_seed = 11U;
  constexpr uint32_t q_seed = 12U;
  auto x = on_device(lcg_rows(n, d, x_seed));
  auto q = on_device(lcg_rows(m, d, q_seed));
  auto model = neighbors::built_model(
      handle_of(res), {x.data(), n, d},
      ivf_options(CUML_NEIGHBORS_ALGORITHM_IVFFLAT, nlist, 1));
  std::vector<float> previous;
  for (int32_t nprobe = 1; nprobe <= nlist; ++nprobe) {
    model->ivf->nprobe = nprobe;
    const neighbors::search_parts found =
        neighbors::ivf_searched(handle_of(res), *model, q.data(), m, k, "X");
    const std::vector<float> distances =
        read_back(found.distances.data(), found.distances.size());
    for (std::size_t e = 0; e < previous.size(); ++e) {
      EXPECT_LE(distances[e], previous[e])
          << "nprobe " << nprobe << " at " << e;
    }
    previous = distances;
  }
}

TEST(IvfFlatSearch, RowsWiderThan256AreSorted) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  constexpr int64_t n = 2000;
  constexpr int64_t d = 8;
  constexpr int64_t m = 50;
  constexpr int64_t k = 300;
  constexpr int32_t nlist = 8;
  constexpr uint32_t x_seed = 13U;
  constexpr uint32_t q_seed = 14U;
  auto x = on_device(lcg_rows(n, d, x_seed));
  auto q = on_device(lcg_rows(m, d, q_seed));
  auto model = neighbors::built_model(
      handle_of(res), {x.data(), n, d},
      ivf_options(CUML_NEIGHBORS_ALGORITHM_IVFFLAT, nlist, nlist));
  const neighbors::search_parts found =
      neighbors::ivf_searched(handle_of(res), *model, q.data(), m, k, "X");
  const std::vector<float> distances =
      read_back(found.distances.data(), found.distances.size());
  for (int64_t r = 0; r < m; ++r) {
    for (int64_t j = 1; j < k; ++j) {
      const auto e = static_cast<std::size_t>((r * k) + j);
      EXPECT_LE(distances[e - 1], distances[e]) << "row " << r << " at " << j;
    }
  }
}

}  // namespace
}  // namespace cumlrkt::test
