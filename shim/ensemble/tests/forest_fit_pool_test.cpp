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
  pooled_fit() {
    constexpr int32_t batch = 1000;
    call.options.max_batch_size = batch;
    ensemble::settle_streams(own, 2);
    ensemble::trim_pool();
    before_ = reserved();
  }
  [[nodiscard]] int64_t grown() const {
    return reserved() - before_;
  }

 private:
  static constexpr fit_shape histograms{.n = 2000, .d = 12, .k = 20};
  resources res_;
  int64_t before_ = 0;

 public:
  fit_call<float> call{res_, histograms};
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

TEST(ForestFitPool, ARefusedTrialGivesItsMemoryBack) {
  CUMLRKT_REQUIRE_GPU();
  const pooled_fit fit;
  const auto checked = fit.call.checked();
  // One byte short, so that all but the last stream's blocks are held.
  const int64_t pinned = ensemble::total(ensemble::fit_blocks(checked.size),
                                         ensemble::memory::pinned);
  const rmm::mr::limiting_resource_adaptor too_little(
      rmm::mr::pinned_host_memory_resource{},
      static_cast<std::size_t>(pinned - 1));
  EXPECT_TRUE(is_refused(fit, checked.size, too_little));
  EXPECT_LT(fit.grown(), estimate(checked) / 4);
}

TEST(ForestFitPool, ATrialThatSucceedsKeepsItsMemoryForTheFit) {
  CUMLRKT_REQUIRE_GPU();
  const pooled_fit fit;
  const auto checked = fit.call.checked();
  ensemble::require_room(fit.own, checked.size);
  EXPECT_GE(reserved(), estimate(checked));
}

TEST(ForestFitPool, AFitGivesItsMemoryBackBeforeItsForestIsPublished) {
  CUMLRKT_REQUIRE_GPU();
  const pooled_fit fit;
  const auto checked = fit.call.checked();
  int64_t at_publish = -1;
  ensemble::fit_alone(
      fit.call.handle(), [&] { return fit.call.checked(); },
      [&](ensemble::fitted<float>&& /*forest*/) { at_publish = fit.grown(); });
  EXPECT_GE(at_publish, 0);
  EXPECT_LT(at_publish, estimate(checked) / 4);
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
