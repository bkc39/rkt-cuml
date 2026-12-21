#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "../src/knn_device.hpp"
#include "index_fixture.hpp"

namespace cumlrkt::test {
namespace {

neighbors::padded_row padded(const std::vector<float>& d, int64_t m,
                             int64_t width) {
  const auto on = on_device(d);
  return neighbors::first_padded_row(on.data(), m, width,
                                     rmm::cuda_stream_default);
}

TEST(FirstPaddedRow, NamesTheFirstRowWithANonFiniteDistance) {
  CUMLRKT_REQUIRE_GPU();
  constexpr float inf = std::numeric_limits<float>::infinity();
  const neighbors::padded_row none =
      padded({1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F}, 2, 3);
  EXPECT_EQ(none.row, -1);
  const neighbors::padded_row second =
      padded({1.0F, 2.0F, 3.0F, 4.0F, inf, inf, 5.0F, inf, inf}, 3, 3);
  EXPECT_EQ(second.row, 1);
  EXPECT_EQ(second.held, 1);
  const neighbors::padded_row negative =
      padded({-inf, -inf, -inf, 1.0F, 2.0F, 3.0F}, 2, 3);
  EXPECT_EQ(negative.row, 0);
  EXPECT_EQ(negative.held, 0);
}

TEST(IvfPadding, ARowTheProbedListsCannotFillIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  constexpr int64_t n = 64;
  constexpr int64_t d = 4;
  constexpr int64_t k = 10;
  const std::vector<float> host = lcg_rows(n, d, 3U);
  auto x = on_device(host);
  for (const int32_t algorithm :
       {CUML_NEIGHBORS_ALGORITHM_IVFFLAT, CUML_NEIGHBORS_ALGORITHM_IVFPQ}) {
    auto model = neighbors::built_model(handle_of(res), {x.data(), n, d},
                                        ivf_options(algorithm, n, 1));
    const std::string refusal = refusal_of([&] {
      static_cast<void>(neighbors::ivf_searched(handle_of(res), *model,
                                                x.data(), n, k, "X"));
    });
    EXPECT_TRUE(refusal.starts_with("X: row 0: the probed lists hold "))
        << refusal;
    EXPECT_TRUE(refusal.ends_with(
        " rows, fewer than 10; raise #:nprobe or lower #:nlist"))
        << refusal;
  }
}

}  // namespace
}  // namespace cumlrkt::test
