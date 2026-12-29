#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <raft/core/handle.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <stdexcept>
#include <thread>
#include <vector>

#include "ensemble_fixture.hpp"
#include "forest_fit.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_fit_trial.hpp"
#include "forest_memory_fixture.hpp"

namespace cumlrkt::test {
namespace {

// What raft's pool has from CUDA, in use or not.
int64_t reserved() {
  auto current = rmm::mr::get_current_device_resource_ref();
  const auto* pool =
      cuda::mr::resource_cast<rmm::mr::cuda_async_memory_resource>(&current);
  std::uint64_t bytes = 0;
  if (pool == nullptr ||
      cudaMemPoolGetAttribute(pool->pool_handle(),
                              cudaMemPoolAttrReservedMemCurrent,
                              &bytes) != cudaSuccess) {
    throw std::runtime_error("raft's resource is not a pool");
  }
  return static_cast<int64_t>(bytes);
}

// A fit of two streams, from an empty pool.
class pooled_fit {
 public:
  explicit pooled_fit(const fit_shape& shape = {.n = 2000, .d = 12, .k = 20})
      : call(res_, shape) {
    constexpr int32_t batch = 1000;
    call.options.max_batch_size = batch;
    drain();
  }
  void drain() {
    ensemble::settle_streams(own, 2);
    ensemble::trim_pool();
    before_ = reserved();
  }
  [[nodiscard]] int64_t grown() const {
    return reserved() - before_;
  }

 private:
  resources res_;
  int64_t before_ = 0;

 public:
  fit_call<float> call;
  raft::handle_t own = ensemble::with_streams(call.handle(), 2);
};

// Keeps each stream busy for a while after whatever it frees.
class naps {
 public:
  watching calls() {
    return {.before = [](std::size_t) {},
            .after = [](std::size_t) {},
            .freed = [this](std::size_t,
                            cuda::stream_ref stream) { start(stream); }};
  }
  [[nodiscard]] bool some_and_all_over() const {
    const bool over = started_ > 0 && over_ == started_;
    // Whatever is not over yet writes here.
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    return over;
  }

 private:
  void start(cuda::stream_ref stream) {
    const auto nap = [](void* over) {
      constexpr std::chrono::milliseconds busy(20);
      std::this_thread::sleep_for(busy);
      ++*static_cast<std::atomic<int>*>(over);
    };
    if (cudaLaunchHostFunc(stream.get(), nap, &over_) == cudaSuccess) {
      ++started_;
    }
  }

  std::atomic<int> started_ = 0;
  std::atomic<int> over_ = 0;
};

bool is_refused(const pooled_fit& fit, const ensemble::forest_size& size,
                const ensemble::host_resource& pinned) {
  try {
    ensemble::require_room(fit.own, size, pinned);
    return false;
  } catch (const ensemble::no_room&) {
    return true;
  }
}

struct aftermath {
  bool refused;
  int64_t left;
};

// What a fit leaves in the pool when it publishes, or once it is refused.
aftermath run_alone(const pooled_fit& fit,
                    const ensemble::host_resource& pinned) {
  int64_t left = -1;
  try {
    ensemble::fit_alone(
        fit.call.handle(), [&] { return fit.call.checked(); },
        [&](ensemble::fitted<float>&& /*forest*/) { left = fit.grown(); },
        pinned);
    return {false, left};
  } catch (const ensemble::no_room&) {
    return {true, fit.grown()};
  }
}

void expect_an_empty_pool(const pooled_fit& fit, int64_t held) {
  // One byte short, all but the last stream's blocks are held.
  const int64_t pinned = ensemble::total(
      ensemble::fit_blocks(fit.call.checked().size), ensemble::memory::pinned);
  for (const int64_t bytes : {pinned, pinned - 1}) {
    const auto [refused, left] =
        run_alone(fit, rmm::mr::limiting_resource_adaptor(
                           rmm::mr::pinned_host_memory_resource{},
                           static_cast<std::size_t>(bytes)));
    EXPECT_EQ(refused, bytes < pinned);
    EXPECT_GE(left, 0) << refused;
    EXPECT_LT(left, held / 4) << refused;
  }
}

TEST(ForestFitPool, AFitAndARefusalGiveTheirMemoryBack) {
  CUMLRKT_REQUIRE_GPU();
  const pooled_fit fit;
  expect_an_empty_pool(fit, estimate(fit.call.checked()));
}

// The checks make a buffer of weights, which outlives the trees.
TEST(ForestFitPool, AFitAndARefusalGiveTheirWeightsBack) {
  CUMLRKT_REQUIRE_GPU();
  constexpr fit_shape many_rows{.n = 8'000'000, .d = 1, .k = 2};
  pooled_fit fit(many_rows);
  fit.call.weigh(std::vector<float>(many_rows.n, 1));
  fit.call.options.max_batch_size = 1;
  fit.call.options.n_bins = 2;
  fit.call.options.max_depth = 1;
  fit.drain();
  expect_an_empty_pool(fit, many_rows.n * int64_t{sizeof(double)});
}

TEST(ForestFitPool, ATrialThatSucceedsKeepsItsMemoryForTheFit) {
  CUMLRKT_REQUIRE_GPU();
  const pooled_fit fit;
  const auto checked = fit.call.checked();
  ensemble::require_room(fit.own, checked.size);
  EXPECT_GE(reserved(), estimate(checked));
}

// Memory is free only when its stream reaches the release.
TEST(ForestFitPool, ATrialEndsWithItsStreamsIdle) {
  CUMLRKT_REQUIRE_GPU();
  const pooled_fit fit;
  const ensemble::forest_size size = fit.call.checked().size;
  for (const std::size_t pinned : {std::size_t{0}, std::size_t{1} << 30}) {
    naps busy;
    const watched watch(busy.calls());
    const rmm::mr::limiting_resource_adaptor resource(
        rmm::mr::pinned_host_memory_resource{}, pinned);
    EXPECT_EQ(is_refused(fit, size, resource), pinned == 0);
    EXPECT_TRUE(busy.some_and_all_over()) << pinned;
  }
}

TEST(ForestFitPool, AFitEndsWithItsStreamsIdle) {
  CUMLRKT_REQUIRE_GPU();
  pooled_fit fit;
  fit.call.options.max_depth = 1;
  fit.call.options.n_estimators = 2;
  const auto checked = fit.call.checked();
  naps busy;
  const watched watch(busy.calls());
  static_cast<void>(ensemble::grow(fit.call.handle(), checked));
  EXPECT_TRUE(busy.some_and_all_over());
}

}  // namespace
}  // namespace cumlrkt::test
