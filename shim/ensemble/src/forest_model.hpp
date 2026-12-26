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
#include <variant>
#include <vector>

#include "cumlrkt/model.hpp"
#include "cumlrkt/support.hpp"
#include "ensemble_kinds.hpp"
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
        trim_(raft::resource::get_device_id(handle), stream_of(handle)),
        device_(nvforest::import_from_treelite_model(
            *host, nvforest::preferred_tree_layout, 0, std::nullopt,
            nvforest::device_type::gpu, raft::resource::get_device_id(handle),
            stream_of(handle).get())),
        host_(std::move(host)) {
    settle(handle);
  }

  [[nodiscard]] const forest_shape& shape() const {
    return shape_;
  }
  [[nodiscard]] int64_t opaque_bytes() const {
    return opaque_bytes_;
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
  static int64_t footprint(const treelite::Model& model,
                           const forest_shape& shape) {
    constexpr int64_t host_and_device_bytes_per_node = 112;
    const int64_t value_bytes = shape.dtype == RR_DTYPE_FLOAT32
                                    ? int64_t{sizeof(float)}
                                    : int64_t{sizeof(double)};
    int64_t nodes = 0;
    std::visit(
        [&](const auto& preset) {
          for (const auto& tree : preset.trees) {
            nodes += tree.num_nodes;
          }
        },
        model.variant_);
    const int64_t leaves = (nodes + shape.n_trees) / 2;
    return (nodes * host_and_device_bytes_per_node) +
           (shape.leaf_size > 1 ? 2 * leaves * shape.leaf_size * value_bytes
                                : 0);
  }

  forest_shape shape_;
  int64_t opaque_bytes_;
  default_pool_trim trim_;
  std::optional<nvforest::forest_model> device_;
  std::unique_ptr<treelite::Model> host_;
  std::shared_mutex host_guard_;
};

}  // namespace cumlrkt::ensemble
