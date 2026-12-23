#include "../src/front_padded.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>
#include <set>
#include <thread>
#include <utility>
#include <vector>

#include "../src/approximate.hpp"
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
constexpr int dirty_byte = 0xFF;
constexpr std::size_t probe_bytes = 256;
constexpr std::size_t build_cap_bytes = 1024;
constexpr int64_t capped_n = 1000;
constexpr int64_t capped_d = 2;
constexpr auto build_deadline = std::chrono::seconds(120);

class dirty_resource {
 public:
  explicit dirty_resource(const rmm::device_async_resource_ref& upstream)
      : upstream_(upstream) {}

  bool operator==(const dirty_resource& other) const noexcept {
    return upstream_ == other.upstream_;
  }

  void* allocate(cuda::stream_ref stream, std::size_t bytes,
                 std::size_t alignment) {
    void* ptr = upstream_.allocate(stream, bytes, alignment);
    EXPECT_EQ(cudaMemsetAsync(ptr, dirty_byte, bytes, stream.get()),
              cudaSuccess);
    return ptr;
  }

  void deallocate(cuda::stream_ref stream, void* ptr, std::size_t bytes,
                  std::size_t alignment) noexcept {
    upstream_.deallocate(stream, ptr, bytes, alignment);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    void* ptr = upstream_.allocate_sync(bytes, alignment);
    EXPECT_EQ(cudaMemset(ptr, dirty_byte, bytes), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    return ptr;
  }

  void deallocate_sync(void* ptr, std::size_t bytes,
                       std::size_t alignment) noexcept {
    upstream_.deallocate_sync(ptr, bytes, alignment);
  }

  friend void get_property(const dirty_resource& /*resource*/,
                           cuda::mr::device_accessible /*property*/) noexcept {}

 private:
  rmm::device_async_resource_ref upstream_;
};

class allocation_cap {
 public:
  explicit allocation_cap(std::size_t limit)
      : previous_(rmm::mr::set_current_device_resource(
            rmm::mr::cuda_memory_resource{})),
        cap_(previous_, limit) {
    rmm::mr::set_current_device_resource(cap_);
  }
  ~allocation_cap() {
    rmm::mr::set_current_device_resource(std::move(previous_));
  }
  allocation_cap(const allocation_cap&) = delete;
  allocation_cap& operator=(const allocation_cap&) = delete;
  allocation_cap(allocation_cap&&) = delete;
  allocation_cap& operator=(allocation_cap&&) = delete;

  [[nodiscard]] std::size_t allocated() const {
    return cap_.get_allocated_bytes();
  }

 private:
  cuda::mr::any_resource<cuda::mr::device_accessible> previous_;
  rmm::mr::limiting_resource_adaptor cap_;
};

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
    x.insert(x.end(), pool.begin() + (r * c.d), pool.begin() + ((r + 1) * c.d));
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
  const neighbors::rbc_index index = neighbors::built_rbc(
      h, {x.data(), n, d}, CUML_NEIGHBORS_METRIC_EUCLIDEAN);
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

TEST(FrontPadded, SyncPadIsZeroedBeforeReturn) {
  CUMLRKT_REQUIRE_GPU();
  constexpr std::size_t bytes = 4096;
  constexpr std::size_t pad = neighbors::front_pad_bytes;
  const allocation_meter meter;
  {
    neighbors::front_padded_resource padded{
        dirty_resource{rmm::mr::get_current_device_resource_ref()}};
    auto* ptr = static_cast<std::byte*>(
        padded.allocate_sync(bytes, rmm::CUDA_ALLOCATION_ALIGNMENT));
    EXPECT_EQ(meter.current(), static_cast<int64_t>(bytes + pad));
    const rmm::cuda_stream reader{rmm::cuda_stream::flags::non_blocking};
    std::vector<std::byte> seen(pad + bytes);
    EXPECT_EQ(cudaMemcpyAsync(seen.data(), ptr - pad, seen.size(),
                              cudaMemcpyDeviceToHost, reader.value()),
              cudaSuccess);
    reader.synchronize();
    EXPECT_TRUE(std::all_of(seen.begin(), seen.begin() + pad,
                            [](std::byte b) { return b == std::byte{0}; }));
    EXPECT_TRUE(std::all_of(seen.begin() + pad, seen.end(), [](std::byte b) {
      return b == std::byte{dirty_byte};
    }));
    padded.deallocate_sync(ptr, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
  }
  EXPECT_EQ(meter.current(), 0);
}

void throws_under_cap(const std::vector<float>& host) {
  const resources res;
  const raft::handle_t& h = handle_of(res);
  auto x = on_device(host);
  const allocation_cap cap{build_cap_bytes};
  EXPECT_ANY_THROW(neighbors::built_rbc(h, {x.data(), capped_n, capped_d},
                                        CUML_NEIGHBORS_METRIC_EUCLIDEAN));
  EXPECT_EQ(cap.allocated(), 0U);
  rmm::device_async_resource_ref current =
      rmm::mr::get_current_device_resource_ref();
  void* probe =
      current.allocate_sync(probe_bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
  EXPECT_EQ(cap.allocated(), probe_bytes);
  current.deallocate_sync(probe, probe_bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
}

void builds_in_time(const std::vector<float>& host) {
  std::packaged_task<void()> build{[host] { built_over(host, capped_d); }};
  std::future<void> done = build.get_future();
  std::thread(std::move(build)).detach();
  ASSERT_EQ(done.wait_for(build_deadline), std::future_status::ready);
  done.get();
}

TEST(FrontPadded, ThrowingBuildRestoresTheResource) {
  CUMLRKT_REQUIRE_GPU();
  const std::vector<float> rows = lcg_rows(capped_n, capped_d, grid_seed);
  throws_under_cap(rows);
  builds_in_time(rows);
}

TEST(FrontPadded, GridLandmarks) {
  CUMLRKT_REQUIRE_GPU();
  built_over(grid_rows(grid_n, 1, grid_seed), 1);
}

TEST(FrontPadded, DuplicatedLandmarks) {
  CUMLRKT_REQUIRE_GPU();
  for (const int64_t d : {1, 2, 3}) {
    for (const int64_t values : {4, 8}) {
      built_over(
          cycled_rows(
              {.n = cycled_n, .d = d, .values = values, .seed = cycled_seed}),
          d);
    }
  }
}

TEST(FrontPadded, OffsetLandmarks) {
  CUMLRKT_REQUIRE_GPU();
  for (const int64_t d : {1, 2, 3}) {
    for (const uint32_t seed : {1U, 2U, 3U, 4U, 5U}) {
      for (const float offset : {far_offset, near_offset}) {
        built_over(
            offset_clustered_rows(
                {.n = clustered_n, .d = d, .offset = offset, .seed = seed}),
            d);
      }
    }
  }
}

}  // namespace
}  // namespace cumlrkt::test
