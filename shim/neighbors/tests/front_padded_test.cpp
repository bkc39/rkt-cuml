#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <rmm/device_uvector.hpp>
#include <set>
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

constexpr float grid_levels = 4.0F;
constexpr int64_t grid_n = 1000;
constexpr uint32_t grid_seed = 31U;
constexpr int64_t cycled_n = 400;
constexpr uint32_t cycled_seed = 7U;
constexpr int64_t clustered_n = 4000;
constexpr float far_offset = 1000.0F;
constexpr float near_offset = 100.0F;
constexpr float centre_spread = 2.0F;

std::vector<float> grid_rows(int64_t n, int64_t d, uint32_t seed) {
  std::vector<float> x = lcg_rows(n, d, seed);
  std::ranges::transform(x, x.begin(),
                         [](float v) { return std::floor(v * grid_levels); });
  return x;
}

struct cycle {
  int64_t n;
  int64_t d;
  int64_t values;
  uint32_t seed;
};

std::vector<float> cycled_rows(const cycle& c) {
  const std::vector<float> pool = lcg_rows(c.values, c.d, c.seed);
  std::vector<float> x;
  for (int64_t i = 0; i < c.n; ++i) {
    const int64_t r = i % c.values;
    x.insert(x.end(), pool.begin() + (r * c.d),
             pool.begin() + ((r + 1) * c.d));
  }
  return x;
}

std::vector<float> distinct_rows(const std::vector<float>& x, int64_t d) {
  std::set<std::vector<float>> seen;
  std::vector<float> kept;
  for (std::size_t i = 0; i < x.size(); i += d) {
    std::vector<float> row(x.begin() + static_cast<int64_t>(i),
                           x.begin() + static_cast<int64_t>(i) + d);
    if (seen.insert(row).second) {
      kept.insert(kept.end(), row.begin(), row.end());
    }
  }
  return kept;
}

struct clusters_at {
  int64_t n;
  int64_t d;
  float offset;
  uint32_t seed;
};

std::vector<float> offset_clustered_rows(const clusters_at& at) {
  const auto& [n, d, offset, seed] = at;
  constexpr int64_t clusters = 8;
  constexpr float jitter = 1e-3F;
  const std::vector<float> centres = lcg_rows(clusters, d, seed);
  const std::vector<float> noise = lcg_rows(n, d + 1, seed + 1U);
  std::vector<float> x(static_cast<std::size_t>(n * d));
  for (int64_t i = 0; i < n; ++i) {
    const auto c = static_cast<int64_t>(noise[i * (d + 1)] * clusters);
    for (int64_t j = 0; j < d; ++j) {
      x[(i * d) + j] = offset + (centre_spread * centres[(c * d) + j]) +
                       (jitter * noise[(i * (d + 1)) + j + 1]);
    }
  }
  return distinct_rows(x, d);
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
  built_over(grid_rows(grid_n, 1, grid_seed), 1);
}

TEST(FrontPadded, DuplicatedLandmarks) {
  CUMLRKT_REQUIRE_GPU();
  for (const int64_t d : {1, 2, 3}) {
    for (const int64_t values : {4, 8}) {
      built_over(cycled_rows({.n = cycled_n,
                              .d = d,
                              .values = values,
                              .seed = cycled_seed}),
                 d);
    }
  }
}

TEST(FrontPadded, OffsetLandmarks) {
  CUMLRKT_REQUIRE_GPU();
  for (const int64_t d : {1, 2, 3}) {
    for (const uint32_t seed : {1U, 2U, 3U, 4U, 5U}) {
      for (const float offset : {far_offset, near_offset}) {
        built_over(offset_clustered_rows({.n = clustered_n,
                                          .d = d,
                                          .offset = offset,
                                          .seed = seed}),
                   d);
      }
    }
  }
}

}  // namespace
}  // namespace cumlrkt::test
