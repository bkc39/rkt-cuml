#pragma once

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <functional>
#include <raft/core/handle.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/resource_ref.hpp>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ensemble_fixture.hpp"
#include "forest_fit.hpp"
#include "forest_fit_fixture.hpp"
#include "forest_fit_footprint.hpp"

namespace cumlrkt::test {

using device_resource = cuda::mr::any_resource<cuda::mr::device_accessible>;

// Puts an adaptor over the resource that the fits really use.
template <typename Adaptor>
class adapted {
 public:
  template <typename... Args>
  explicit adapted(Args... args)
      : previous_(rmm::mr::get_current_device_resource_ref()),
        adaptor(previous_, args...) {
    rmm::mr::set_current_device_resource(adaptor);
  }
  ~adapted() {
    rmm::mr::set_current_device_resource(std::move(previous_));
  }
  adapted(const adapted&) = delete;
  adapted& operator=(const adapted&) = delete;
  adapted(adapted&&) = delete;
  adapted& operator=(adapted&&) = delete;

 private:
  device_resource previous_;

 public:
  Adaptor adaptor;
};

// What raft's pool has from CUDA, in use or not.
inline int64_t reserved() {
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

using metered = adapted<rmm::mr::statistics_resource_adaptor>;
using capped = adapted<rmm::mr::limiting_resource_adaptor>;

// What to call around each allocation and after each release, on the thread
// that makes it.
struct watching {
  std::function<void(std::size_t)> before;
  std::function<void(std::size_t)> after;
  std::function<void(std::size_t, cuda::stream_ref)> freed;
};

class watching_adaptor {
 public:
  watching_adaptor(const rmm::device_async_resource_ref& upstream,
                   const watching* calls)
      : upstream_(upstream), calls_(calls) {}

  bool operator==(const watching_adaptor& other) const noexcept {
    return calls_ == other.calls_;
  }
  void* allocate(cuda::stream_ref stream, std::size_t bytes,
                 std::size_t alignment) {
    calls_->before(bytes);
    void* ptr = upstream_.allocate(stream, bytes, alignment);
    calls_->after(bytes);
    return ptr;
  }
  void deallocate(cuda::stream_ref stream, void* ptr, std::size_t bytes,
                  std::size_t alignment) noexcept {
    upstream_.deallocate(stream, ptr, bytes, alignment);
    calls_->freed(bytes, stream);
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    return upstream_.allocate_sync(bytes, alignment);
  }
  void deallocate_sync(void* ptr, std::size_t bytes,
                       std::size_t alignment) noexcept {
    upstream_.deallocate_sync(ptr, bytes, alignment);
  }
  friend void get_property(const watching_adaptor& /*resource*/,
                           cuda::mr::device_accessible /*property*/) noexcept {}

 private:
  rmm::device_async_resource_ref upstream_;
  const watching* calls_;
};

class watched {
 public:
  explicit watched(watching calls) : calls_(std::move(calls)), over_(&calls_) {}

 private:
  watching calls_;
  adapted<watching_adaptor> over_;
};

template <typename Run>
int64_t peak_of(Run&& run) {
  const metered meter;
  std::forward<Run>(run)();
  return meter.adaptor.get_bytes_counter().peak;
}

template <typename T, typename L>
int64_t estimate(const ensemble::training<T, L>& t) {
  return ensemble::total(ensemble::fit_blocks(t.size),
                         ensemble::memory::device);
}

template <typename T, typename L>
int64_t fitted_peak(const fit_call<T, L>& call,
                    const ensemble::training<T, L>& checked) {
  const raft::handle_t handle =
      ensemble::with_streams(call.handle(), checked.size.streams);
  std::vector<T> importances(static_cast<std::size_t>(call.shape.d));
  forest model;
  return peak_of([&] {
    const auto marks =
        ensemble::run_region(handle, checked, model.out(), importances.data());
  });
}

// Runs what may end the process in one of its own. It must exit with 0 and have
// printed the text.
inline void expect_in_a_child(void (*run)(), const char* printed) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(run(), ::testing::ExitedWithCode(0), printed);
}

}  // namespace cumlrkt::test
