#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <rmm/device_uvector.hpp>
#include <vector>

#include "../src/approximate.hpp"
#include "../src/front_padded.hpp"
#include "cumlrkt/neighbors.h"
#include "index_fixture.hpp"
#include "neighbors_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int64_t pad_floats =
    static_cast<int64_t>(neighbors::front_pad_bytes / sizeof(float));

std::vector<float> grid_rows(int64_t n, int64_t d, uint32_t seed) {
  std::vector<float> x = lcg_rows(n, d, seed);
  std::ranges::transform(x, x.begin(),
                         [](float v) { return std::floor(v * 4.0F); });
  return x;
}

std::vector<float> duplicated_rows(int64_t n, int64_t d, uint32_t seed) {
  constexpr int64_t copies = 4;
  const std::vector<float> distinct = lcg_rows(n / copies, d, seed);
  std::vector<float> x;
  for (int64_t i = 0; i < n / copies; ++i) {
    for (int64_t c = 0; c < copies; ++c) {
      x.insert(x.end(), distinct.begin() + (i * d),
               distinct.begin() + ((i + 1) * d));
    }
  }
  return x;
}

std::vector<float> offset_clustered_rows(int64_t n, int64_t d, float offset,
                                         uint32_t seed) {
  constexpr int64_t clusters = 8;
  constexpr float jitter = 1e-3F;
  const std::vector<float> centres = lcg_rows(clusters, d, seed);
  const std::vector<float> noise = lcg_rows(n, d + 1, seed + 1U);
  std::vector<float> x(static_cast<std::size_t>(n * d));
  for (int64_t i = 0; i < n; ++i) {
    const auto c = static_cast<int64_t>(noise[i * (d + 1)] * clusters);
    for (int64_t j = 0; j < d; ++j) {
      x[(i * d) + j] = offset + (2.0F * centres[(c * d) + j]) +
                       (jitter * noise[(i * (d + 1)) + j + 1]);
    }
  }
  return x;
}

bool distinct(const std::vector<float>& x, int64_t d) {
  std::vector<std::vector<float>> rows;
  for (std::size_t i = 0; i < x.size(); i += d) {
    rows.emplace_back(x.begin() + static_cast<int64_t>(i),
                      x.begin() + static_cast<int64_t>(i) + d);
  }
  std::ranges::sort(rows);
  return std::ranges::adjacent_find(rows) == rows.end();
}

void built_over(const std::vector<float>& host, int64_t d) {
  const resources res;
  const raft::handle_t& h = handle_of(res);
  const auto n = static_cast<int64_t>(host.size()) / d;
  auto x = on_device(host);
  const neighbors::rbc_index index =
      neighbors::built_rbc(h, {x.data(), n, d}, CUML_NEIGHBORS_METRIC_EUCLIDEAN);
  EXPECT_NE(index.get(), 0U);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST(FrontPadded, PadIsZeroed) {
  CUMLRKT_REQUIRE_GPU();
  constexpr std::size_t n = 100;
  std::vector<float> ones(pad_floats + n, 1.0F);
  const neighbors::front_padded_window window;
  rmm::device_uvector<float> buffer(n, rmm::cuda_stream_default);
  EXPECT_EQ(cudaMemcpy(buffer.data(), ones.data(), n * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  const std::vector<float> seen =
      read_back(buffer.data() - pad_floats, pad_floats + n);
  EXPECT_TRUE(std::all_of(seen.begin(), seen.begin() + pad_floats,
                          [](float v) { return v == 0.0F; }));
  EXPECT_TRUE(std::all_of(seen.begin() + pad_floats, seen.end(),
                          [](float v) { return v == 1.0F; }));
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(buffer.data()) %
                rmm::CUDA_ALLOCATION_ALIGNMENT,
            0U);
}

TEST(FrontPadded, BuffersFreeThroughTheirResource) {
  CUMLRKT_REQUIRE_GPU();
  constexpr std::size_t bytes = 4096;
  const allocation_meter meter;
  std::unique_ptr<rmm::device_uvector<std::byte>> inside;
  {
    const neighbors::front_padded_window window;
    inside = std::make_unique<rmm::device_uvector<std::byte>>(
        bytes, rmm::cuda_stream_default);
  }
  EXPECT_EQ(meter.current(),
            static_cast<int64_t>(bytes + neighbors::front_pad_bytes));
  {
    const rmm::device_uvector<std::byte> outside(bytes,
                                                 rmm::cuda_stream_default);
    EXPECT_EQ(meter.current(),
              static_cast<int64_t>((2 * bytes) + neighbors::front_pad_bytes));
  }
  inside.reset();
  EXPECT_EQ(meter.current(), 0);
}

TEST(FrontPadded, GridLandmarks) {
  CUMLRKT_REQUIRE_GPU();
  built_over(grid_rows(1000, 1, 31U), 1);
}

TEST(FrontPadded, DuplicatedLandmarks) {
  CUMLRKT_REQUIRE_GPU();
  for (const int64_t d : {1, 2, 3}) {
    built_over(duplicated_rows(1000, d, 7U), d);
  }
}

TEST(FrontPadded, OffsetLandmarks) {
  CUMLRKT_REQUIRE_GPU();
  for (const int64_t d : {1, 2, 3}) {
    const std::vector<float> x = offset_clustered_rows(1000, d, 1000.0F, 5U);
    ASSERT_TRUE(distinct(x, d));
    built_over(x, d);
  }
}

}  // namespace
}  // namespace cumlrkt::test
