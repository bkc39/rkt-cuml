#pragma once

#include <cuda_runtime_api.h>
#include <treelite/tree.h>

#include <cstdint>
#include <cuda/stream>
#include <memory>
#include <mutex>
#include <nvforest/treelite_importer.hpp>
#include <optional>
#include <raft/core/handle.hpp>
#include <raft/core/resource/device_id.hpp>
#include <shared_mutex>
#include <utility>
#include <vector>

#include "cumlrkt/model.hpp"
#include "cumlrkt/support.hpp"
#include "ensemble_kinds.hpp"
#include "forest_footprint.hpp"
#include "forest_infinity.hpp"
#include "forest_scan.hpp"
#include "forest_view.hpp"

namespace cumlrkt::ensemble {

// nvForest allocates from CUDA's default pool, which keeps what is freed and
// lends none of it to raft's arrays. Destroyed after the forest that it serves.
class default_pool_trim {
 public:
  default_pool_trim(int device, cuda::stream_ref stream)
      : device_(device), stream_(stream) {}
  ~default_pool_trim() {
    trim();
  }
  default_pool_trim(const default_pool_trim&) = delete;
  default_pool_trim& operator=(const default_pool_trim&) = delete;
  default_pool_trim(default_pool_trim&&) = delete;
  default_pool_trim& operator=(default_pool_trim&&) = delete;

  void trim() const noexcept {
    cudaMemPool_t pool = nullptr;
    static_cast<void>(cudaStreamSynchronize(stream_.get()));
    if (cudaDeviceGetDefaultMemPool(&pool, device_) == cudaSuccess) {
      static_cast<void>(cudaMemPoolTrimTo(pool, 0));
    }
  }

 private:
  int device_;
  cuda::stream_ref stream_;
};

class forest final : public model {
 public:
  forest(const raft::handle_t& handle, std::unique_ptr<treelite::Model>&& host)
      : model(handle, forest_kind),
        shape_(structure("model", view_of(*host)).shape()),
        opaque_bytes_(footprint(*host, shape_)),
        refuses_infinity_(splits_at_infinity(*host)),
        trim_(raft::resource::get_device_id(handle), stream_of(handle)),
        device_(std::make_unique<nvforest::forest_model>(
            nvforest::import_from_treelite_model(
                *host, nvforest::preferred_tree_layout, 0, std::nullopt,
                nvforest::device_type::gpu,
                raft::resource::get_device_id(handle),
                stream_of(handle).get()))),
        host_(std::move(host)) {
    settle(handle);
  }

  [[nodiscard]] const forest_shape& shape() const {
    return shape_;
  }
  [[nodiscard]] int64_t opaque_bytes() const {
    return opaque_bytes_;
  }
  // Whether a prediction must refuse +inf in X: nvForest sends it the wrong
  // way.
  [[nodiscard]] bool refuses_infinity() const {
    return refuses_infinity_;
  }

  // Predictions share it: nvForest only reads the forest.
  [[nodiscard]] nvforest::forest_model& device() {
    return *device_;
  }
  template <typename Read>
  auto read_host(Read&& read) {
    const std::shared_lock<std::shared_mutex> shared{host_guard_};
    return std::forward<Read>(read)(std::as_const(*host_));
  }

  // Treelite's serializer writes into the model that it reads, so it takes the
  // lock alone and every other reader of the host model shares it.
  std::vector<char> serialized() {
    const std::unique_lock<std::shared_mutex> alone{host_guard_};
    return host_->SerializeToBuffer();
  }

 protected:
  void drop() noexcept override {
    device_.reset();
    host_.reset();
    trim_.trim();
  }

 private:
  forest_shape shape_;
  int64_t opaque_bytes_;
  bool refuses_infinity_;
  default_pool_trim trim_;
  std::unique_ptr<nvforest::forest_model> device_;
  std::unique_ptr<treelite::Model> host_;
  std::shared_mutex host_guard_;
};

}  // namespace cumlrkt::ensemble
