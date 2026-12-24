#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cuda/memory_resource>
#include <cuda/stream_ref>
#include <memory>
#include <rmm/mr/per_device_resource.hpp>
#include <utility>

#include "raftrkt/error.hpp"

namespace cumlrkt::neighbors {

constexpr std::size_t front_pad_bytes = 256;

// cuVS's ball-cover build reads one float before R_1nn_dists when landmark 0
// owns no rows (U-N28); every allocation made through this resource starts
// after a zeroed pad, so that read sees 0.
class front_padded_resource {
 public:
  explicit front_padded_resource(
      cuda::mr::any_resource<cuda::mr::device_accessible> upstream)
      : upstream_(std::move(upstream)) {}
  front_padded_resource(const front_padded_resource&) = delete;
  front_padded_resource(front_padded_resource&&) = delete;
  front_padded_resource& operator=(const front_padded_resource&) = delete;
  front_padded_resource& operator=(front_padded_resource&&) = delete;
  ~front_padded_resource() = default;

  bool operator==(const front_padded_resource& other) const noexcept {
    return this == std::addressof(other);
  }

  void* allocate(cuda::stream_ref stream, std::size_t bytes,
                 std::size_t alignment) {
    const std::size_t pad = pad_for(alignment);
    auto* base = static_cast<std::byte*>(
        upstream_.allocate(stream, bytes + pad, alignment));
    const cudaError_t status = cudaMemsetAsync(base, 0, pad, stream.get());
    if (status != cudaSuccess) {
      upstream_.deallocate(stream, base, bytes + pad, alignment);
      raftrkt::cuda_check(status, "cudaMemsetAsync");
    }
    return base + pad;
  }

  void deallocate(cuda::stream_ref stream, void* ptr, std::size_t bytes,
                  std::size_t alignment) noexcept {
    const std::size_t pad = pad_for(alignment);
    upstream_.deallocate(stream, static_cast<std::byte*>(ptr) - pad,
                         bytes + pad, alignment);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    const std::size_t pad = pad_for(alignment);
    auto* base = static_cast<std::byte*>(
        upstream_.allocate_sync(bytes + pad, alignment));
    // cudaMemset is asynchronous on the default stream; a synchronous
    // allocation may be used on any stream, so the zeroing completes first.
    cudaError_t status = cudaMemset(base, 0, pad);
    if (status == cudaSuccess) {
      status = cudaDeviceSynchronize();
    }
    if (status != cudaSuccess) {
      upstream_.deallocate_sync(base, bytes + pad, alignment);
      raftrkt::cuda_check(status, "cudaMemset");
    }
    return base + pad;
  }

  void deallocate_sync(void* ptr, std::size_t bytes,
                       std::size_t alignment) noexcept {
    const std::size_t pad = pad_for(alignment);
    upstream_.deallocate_sync(static_cast<std::byte*>(ptr) - pad, bytes + pad,
                              alignment);
  }

  friend void get_property(const front_padded_resource& /*resource*/,
                           cuda::mr::device_accessible /*property*/) noexcept {}

 private:
  static constexpr std::size_t pad_for(std::size_t alignment) {
    return std::max(front_pad_bytes, alignment);
  }

  cuda::mr::any_resource<cuda::mr::device_accessible> upstream_;
};

// Installs a front_padded_resource over the current device resource until
// destroyed. Every rmm buffer owns a copy of the resource that allocated it,
// so buffers made in the window free through the padding resource whenever
// they are released, and buffers made outside it never see it.
class front_padded_window {
 public:
  front_padded_window()
      : previous_(rmm::mr::set_current_device_resource(
            cuda::mr::make_shared_resource<front_padded_resource>(
                rmm::mr::get_current_device_resource_ref()))) {}
  front_padded_window(const front_padded_window&) = delete;
  front_padded_window(front_padded_window&&) = delete;
  front_padded_window& operator=(const front_padded_window&) = delete;
  front_padded_window& operator=(front_padded_window&&) = delete;
  ~front_padded_window() {
    rmm::mr::set_current_device_resource(std::move(previous_));
  }

 private:
  cuda::mr::any_resource<cuda::mr::device_accessible> previous_;
};

}  // namespace cumlrkt::neighbors
