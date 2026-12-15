#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../src/knn_device.hpp"
#include "cumlrkt/common.hpp"
#include "neighbors_fixture.hpp"

namespace cumlrkt::test {
namespace {

std::string refusal(const std::vector<int64_t>& host, int64_t n) {
  const auto indices = on_device(host);
  try {
    neighbors::require_in_range(indices.data(),
                                static_cast<int64_t>(host.size()), n,
                                rmm::cuda_stream_default);
  } catch (const std::exception& e) {
    return e.what();
  }
  return "accepted";
}

TEST(IndexRange, AnInjectedOutOfRangeIndexRaises) {
  CUMLRKT_REQUIRE_GPU();
  EXPECT_EQ(refusal({0, 1, 2, 3}, 4), "accepted");
  EXPECT_EQ(refusal({0, 1, 4, 3}, 4),
            "the search returned index 4 outside 0 to 3");
  EXPECT_EQ(refusal({0, -1, 2, 3}, 4),
            "the search returned index -1 outside 0 to 3");
  EXPECT_EQ(refusal({0, 4294967295, 2, 3}, 4),
            "the search returned index 4294967295 outside 0 to 3");
}

TEST(IndexRange, FirstOutOfRangeFindsTheFirst) {
  CUMLRKT_REQUIRE_GPU();
  const auto indices = on_device(std::vector<int64_t>{1, 9, 2, -3});
  EXPECT_EQ(neighbors::first_out_of_range(indices.data(), 4, 0, 5,
                                          rmm::cuda_stream_default),
            1);
  EXPECT_EQ(neighbors::first_out_of_range(indices.data(), 1, 0, 5,
                                          rmm::cuda_stream_default),
            -1);
}

}  // namespace
}  // namespace cumlrkt::test
