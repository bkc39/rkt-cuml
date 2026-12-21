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
  auto x = on_device(lcg_rows(n, d, 11U));
  auto q = on_device(lcg_rows(m, d, 12U));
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
      EXPECT_LE(distances[e], previous[e]) << "nprobe " << nprobe << " at "
                                           << e;
    }
    previous = distances;
  }
}

}  // namespace
}  // namespace cumlrkt::test
