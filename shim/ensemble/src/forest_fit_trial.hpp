#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <raft/core/handle.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <string>
#include <vector>

#include "cumlrkt/support.hpp"
#include "forest_fit_footprint.hpp"
#include "raftrkt/error.hpp"

namespace cumlrkt::ensemble {

using host_resource = cuda::mr::any_resource<cuda::mr::device_accessible>;

// rmm puts "std::bad_alloc: out_of_memory: " before a message.
class no_room : public rmm::out_of_memory {
 public:
  explicit no_room(const std::string& message)
      : rmm::out_of_memory(message), message_(message) {}
  [[nodiscard]] const char* what() const noexcept override {
    return message_.c_str();
  }

 private:
  std::string message_;
};

inline int64_t device_memory() {
  std::size_t available = 0;
  std::size_t all = 0;
  raftrkt::cuda_check(cudaMemGetInfo(&available, &all), "cudaMemGetInfo");
  return static_cast<int64_t>(all);
}

// Holds every block of a fit at once, then frees them all. The handle has the
// fit's stream pool.
inline void try_blocks(const raft::handle_t& handle, const forest_size& size,
                       const host_resource& pinned) {
  const std::vector<block> blocks = fit_blocks(size);
  if (total(blocks, memory::device) > device_memory()) {
    throw no_room(shortfall(size, memory::device));
  }
  const auto stream_for = [&](const block& b) {
    return b.stream == on_handle
               ? stream_of(handle)
               : raft::resource::get_stream_from_stream_pool(
                     handle, static_cast<std::size_t>(b.stream));
  };
  std::vector<rmm::device_buffer> held;
  held.reserve(blocks.size());
  for (const block& b : blocks) {
    try {
      if (b.where == memory::device) {
        held.emplace_back(static_cast<std::size_t>(b.bytes), stream_for(b));
      } else {
        held.emplace_back(static_cast<std::size_t>(b.bytes), stream_for(b),
                          pinned);
      }
    } catch (const rmm::bad_alloc&) {
      throw no_room(shortfall(size, b.where));
    }
  }
}

inline void settle_streams(const raft::handle_t& handle, int64_t streams) {
  for (int64_t i = 0; i < streams; ++i) {
    raftrkt::cuda_check(
        cudaStreamSynchronize(raft::resource::get_stream_from_stream_pool(
                                  handle, static_cast<std::size_t>(i))
                                  .get()),
        "cudaStreamSynchronize");
  }
  settle(handle);
}

// raft's pool keeps what is freed, where no other process can have it. A
// resource that is not raft's own keeps nothing that this could return.
inline cudaError_t try_trim() {
  auto current = rmm::mr::get_current_device_resource_ref();
  const auto* pool =
      cuda::mr::resource_cast<rmm::mr::cuda_async_memory_resource>(&current);
  return pool == nullptr ? cudaSuccess
                         : cudaMemPoolTrimTo(pool->pool_handle(), 0);
}

inline void trim_pool() {
  raftrkt::cuda_check(try_trim(), "cudaMemPoolTrimTo");
}

// Never trims the pool: what a trial that succeeds has freed is the fit's.
inline void require_room(
    const raft::handle_t& handle, const forest_size& size,
    const host_resource& pinned = rmm::mr::pinned_host_memory_resource{}) {
  settle(handle);
  try {
    try_blocks(handle, size, pinned);
  } catch (const no_room&) {
    settle_streams(handle, size.streams);
    throw;
  }
  settle_streams(handle, size.streams);
}

}  // namespace cumlrkt::ensemble
