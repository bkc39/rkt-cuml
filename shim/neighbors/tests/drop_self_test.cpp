#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "../src/knn_device.hpp"
#include "neighbors_fixture.hpp"

namespace cumlrkt::test {
namespace {

struct dropped {
  std::vector<float> distances;
  std::vector<int64_t> indices;
};

dropped drop(const std::vector<float>& d, const std::vector<int64_t>& i,
             int64_t n, int64_t k) {
  const auto dd = on_device(d);
  const auto di = on_device(i);
  rmm::device_uvector<float> od(static_cast<std::size_t>(n * k),
                                rmm::cuda_stream_default);
  rmm::device_uvector<int64_t> oi(static_cast<std::size_t>(n * k),
                                  rmm::cuda_stream_default);
  neighbors::drop_self(dd.data(), di.data(), n, k, od.data(), oi.data(),
                       rmm::cuda_stream_default);
  return {read_back(od.data(), od.size()), read_back(oi.data(), oi.size())};
}

TEST(DropSelf, RemovesSelfWhereverItIsElseTheLast) {
  CUMLRKT_REQUIRE_GPU();
  const std::vector<int64_t> indices{0, 5, 7,  //
                                     4, 1, 9,  //
                                     3, 6, 2,  //
                                     8, 0, 1};
  const std::vector<float> distances{0.0F, 1.0F, 2.0F,  //
                                     0.0F, 0.0F, 3.0F,  //
                                     1.0F, 2.0F, 2.0F,  //
                                     0.5F, 0.5F, 0.75F};
  const dropped got = drop(distances, indices, 4, 2);
  EXPECT_EQ(got.indices, (std::vector<int64_t>{5, 7, 4, 9, 3, 6, 8, 0}));
  EXPECT_EQ(got.distances, (std::vector<float>{1.0F, 2.0F, 0.0F, 3.0F, 1.0F,
                                               2.0F, 0.5F, 0.5F}));
}

TEST(DropSelf, SelfTiedWithAnotherRowLeavesTheOther) {
  CUMLRKT_REQUIRE_GPU();
  const std::vector<int64_t> indices{1, 0, 2, 2, 1, 0};
  const std::vector<float> distances{0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 1.0F};
  const dropped got = drop(distances, indices, 2, 2);
  EXPECT_EQ(got.indices, (std::vector<int64_t>{1, 2, 2, 0}));
  EXPECT_EQ(got.distances, (std::vector<float>{0.0F, 1.0F, 0.0F, 1.0F}));
}

}  // namespace
}  // namespace cumlrkt::test
