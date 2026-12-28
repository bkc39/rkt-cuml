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
#include <tuple>
#include <utility>
#include <vector>

#include "cumlrkt/model.hpp"
#include "cumlrkt/support.hpp"
#include "device_leaves.hpp"
#include "ensemble_kinds.hpp"
#include "forest_footprint.hpp"
#include "forest_infinity.hpp"
#include "forest_leaf_table.hpp"
#include "forest_limits.hpp"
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
        opaque_bytes_(
            held_bytes(*host, shape_, raft::resource::get_device_id(handle))),
        refuses_infinity_(splits_at_infinity(*host)),
        stream_(stream_of(handle)),
        trim_(raft::resource::get_device_id(handle), stream_of(handle)),
        device_(std::make_unique<nvforest::forest_model>(
            nvforest::import_from_treelite_model(
                *host, nvforest::preferred_tree_layout, 0, std::nullopt,
                nvforest::device_type::gpu,
                raft::resource::get_device_id(handle),
                stream_of(handle).get()))),
        one_node_(std::make_unique<buffer<uint8_t>>(
            copied(one_node_trees(*host), stream_))),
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
  // Which trees have one node, a byte for each.
  [[nodiscard]] const uint8_t* one_node() const {
    return one_node_->data();
  }
  // Uploaded by the first that asks; if that fails, the next one tries again.
  template <typename T>
  const device_leaves<T>& leaves() {
    const std::lock_guard<std::mutex> alone{leaves_guard_};
    auto& held = std::get<std::unique_ptr<device_leaves<T>>>(leaves_);
    if (held == nullptr) {
      held = read_host([&](const treelite::Model& host) {
        return std::make_unique<device_leaves<T>>(host, shape_, stream_);
      });
    }
    return *held;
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
    leaves_ = {};
    one_node_.reset();
    device_.reset();
    host_.reset();
    trim_.trim();
  }

 private:
  // The collector learns a model's size once, so leaves that are uploaded later
  // count from the start.
  static int64_t held_bytes(const treelite::Model& host,
                            const forest_shape& shape, int device) {
    const int64_t shared = shape.dtype == RR_DTYPE_FLOAT32
                               ? shared_values<float>(device)
                               : shared_values<double>(device);
    return footprint(host, shape) + (needs_device_leaves(shape, shared)
                                         ? device_leaves_footprint(host, shape)
                                         : 0);
  }

  forest_shape shape_;
  int64_t opaque_bytes_;
  bool refuses_infinity_;
  cuda::stream_ref stream_;
  default_pool_trim trim_;
  std::unique_ptr<nvforest::forest_model> device_;
  std::unique_ptr<buffer<uint8_t>> one_node_;
  std::tuple<std::unique_ptr<device_leaves<float>>,
             std::unique_ptr<device_leaves<double>>>
      leaves_;
  std::mutex leaves_guard_;
  std::unique_ptr<treelite::Model> host_;
  std::shared_mutex host_guard_;
};

}  // namespace cumlrkt::ensemble
