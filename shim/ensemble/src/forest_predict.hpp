#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda/stream>
#include <limits>
#include <nvforest/constants.hpp>
#include <nvforest/infer_kind.hpp>
#include <nvforest/treelite_importer.hpp>
#include <optional>
#include <raft/core/handle.hpp>
#include <raft/core/resource/device_id.hpp>
#include <vector>

#include "cumlrkt/support.hpp"
#include "forest_leaf_table.hpp"
#include "forest_leaves.hpp"
#include "forest_limits.hpp"
#include "forest_model.hpp"
#include "raftrkt/error.hpp"

namespace cumlrkt::ensemble {

// How many values the shared memory of a block holds.
template <typename T>
int64_t shared_values(int device) {
  int bytes = 0;
  raftrkt::cuda_check(
      cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                             device),
      "cudaDeviceGetAttribute");
  return bytes / static_cast<int64_t>(sizeof(T));
}

template <typename T>
buffer<T> copied(const raft::handle_t& handle, const std::vector<T>& host) {
  const cuda::stream_ref stream = stream_of(handle);
  buffer<T> device = scratch<T>(static_cast<int64_t>(host.size()), stream);
  raftrkt::cuda_check(
      cudaMemcpyAsync(device.data(), host.data(), host.size() * sizeof(T),
                      cudaMemcpyHostToDevice, stream.get()),
      "cudaMemcpyAsync");
  settle(handle);
  return device;
}

template <typename T>
class device_leaves {
 public:
  device_leaves(const raft::handle_t& handle, const leaf_table<T>& table,
                int64_t leaf_size)
      : roots_(copied(handle, table.roots)),
        leaves_(copied(handle, table.leaves)),
        values_(copied(handle, table.values)),
        leaf_size_(leaf_size) {}

  [[nodiscard]] leaf_values<T> view() const {
    return {roots_.data(), leaves_.data(), values_.data(),
            static_cast<int64_t>(roots_.size()), leaf_size_};
  }

 private:
  buffer<int64_t> roots_;
  buffer<int64_t> leaves_;
  buffer<T> values_;
  int64_t leaf_size_;
};

template <typename T>
struct host_aggregation {
  std::vector<T> base_scores;
  double average_factor;
  nvforest::detail::postproc_params_t postprocessor;
};

template <typename T>
host_aggregation<T> aggregation_of(const treelite::Model& model) {
  nvforest::treelite_importer<nvforest::preferred_tree_layout> importer;
  const std::vector<double> bias = importer.get_bias(model);
  return {.base_scores = std::vector<T>(bias.begin(), bias.end()),
          .average_factor = importer.get_average_factor(model),
          .postprocessor = importer.get_postproc_params(model)};
}

inline constexpr int64_t every_row = std::numeric_limits<int64_t>::max();

template <typename T>
class predictor {
 public:
  using infer_kind = nvforest::infer_kind;

  predictor(const raft::handle_t& handle, forest& f,
            const matrix<T, int64_t>& x, int64_t row_limit = every_row)
      : handle_(handle),
        stream_(stream_of(handle)),
        forest_(f),
        shape_(f.shape()),
        x_(x),
        row_limit_(row_limit),
        shared_values_(
            shared_values<T>(raft::resource::get_device_id(handle))) {}

  [[nodiscard]] buffer<T> values() const {
    const int64_t outputs = shape_.n_outputs;
    if (fits(infer_kind::default_kind, outputs)) {
      return by_nvforest(infer_kind::default_kind, outputs);
    }
    const device_leaves<T> leaves = device_leaves_of_forest();
    const auto host = forest_.read_host(aggregation_of<T>);
    const buffer<T> base_scores = copied(handle_, host.base_scores);
    const aggregation<T> how{
        .base_scores = base_scores.data(),
        .outputs = outputs,
        .average_factor = static_cast<T>(host.average_factor),
        .constant = static_cast<T>(host.postprocessor.constant),
        .row = host.postprocessor.row,
        .element = host.postprocessor.element};
    return by_leaves(
        outputs, [&](const int32_t* ids, int64_t rows, T* batch_out) {
          sum_leaves(handle_, leaves.view(), how, ids, rows, batch_out);
        });
  }

  [[nodiscard]] int64_t per_tree_columns() const {
    return shape_.n_trees * shape_.leaf_size;
  }

  [[nodiscard]] buffer<T> per_tree() const {
    const int64_t columns = per_tree_columns();
    if (fits(infer_kind::per_tree, columns)) {
      return by_nvforest(infer_kind::per_tree, columns);
    }
    const device_leaves<T> leaves = device_leaves_of_forest();
    return by_leaves(
        columns, [&](const int32_t* ids, int64_t rows, T* batch_out) {
          gather_leaves(handle_, leaves.view(), ids, rows, batch_out);
        });
  }

  [[nodiscard]] buffer<int32_t> leaf_ids() const {
    leaf_scratch by = leaf_scratch_of_forest();
    buffer<int32_t> out = scratch<int32_t>(x_.n * shape_.n_trees, stream_);
    in_batches(shape_.n_trees, [&](int64_t first, int64_t rows) {
      number(by, first, rows, out.data() + (first * shape_.n_trees));
    });
    return out;
  }

 private:
  struct leaf_scratch {
    buffer<uint8_t> one_node;
    buffer<T> written;
    std::optional<nvforest::index_type> chunk;
  };

  [[nodiscard]] bool fits(infer_kind kind, int64_t columns) const {
    return fits_shared_memory(kind, {shape_.n_features, columns},
                              shared_values_);
  }

  [[nodiscard]] int64_t batch_rows(int64_t columns) const {
    return std::min(
        {x_.n, row_limit_, most_rows({shape_.n_features, columns})});
  }

  template <typename Fn>
  void in_batches(int64_t columns, Fn&& fn) const {
    const int64_t most = batch_rows(columns);
    for (int64_t first = 0; first < x_.n; first += most) {
      fn(first, std::min(most, x_.n - first));
    }
  }

  void ask(infer_kind kind, int64_t first, int64_t rows, T* out,
           std::optional<nvforest::index_type> chunk = std::nullopt) const {
    forest_.device().predict(
        stream_.get(), out, x_.data + (first * shape_.n_features),
        static_cast<std::size_t>(rows), nvforest::device_type::gpu,
        nvforest::device_type::gpu, kind, chunk);
  }

  [[nodiscard]] buffer<T> by_nvforest(infer_kind kind, int64_t columns) const {
    buffer<T> out = scratch<T>(x_.n * columns, stream_);
    in_batches(columns, [&](int64_t first, int64_t rows) {
      ask(kind, first, rows, out.data() + (first * columns));
    });
    return out;
  }

  // Leaf numbers are written and not summed, so outputs that do not fit are
  // right as long as each block has a single row.
  [[nodiscard]] leaf_scratch leaf_scratch_of_forest() const {
    require_exact_ids<T>("model", forest_.read_host(largest_tree));
    return {.one_node = copied(handle_, forest_.read_host(one_node_trees)),
            .written = scratch<T>(batch_rows(shape_.n_trees) * shape_.n_trees,
                                  stream_),
            .chunk = fits(infer_kind::leaf_id, shape_.n_trees)
                         ? std::nullopt
                         : std::optional<nvforest::index_type>{1}};
  }

  void number(leaf_scratch& by, int64_t first, int64_t rows,
              int32_t* ids) const {
    ask(infer_kind::leaf_id, first, rows, by.written.data(), by.chunk);
    number_leaves(handle_, by.written.data(), rows, shape_.n_trees,
                  by.one_node.data(), ids);
  }

  [[nodiscard]] device_leaves<T> device_leaves_of_forest() const {
    return {handle_, forest_.read_host(leaves_of<T>), shape_.leaf_size};
  }

  template <typename Fn>
  [[nodiscard]] buffer<T> by_leaves(int64_t columns, Fn&& fn) const {
    leaf_scratch by = leaf_scratch_of_forest();
    buffer<int32_t> ids =
        scratch<int32_t>(batch_rows(shape_.n_trees) * shape_.n_trees, stream_);
    buffer<T> out = scratch<T>(x_.n * columns, stream_);
    in_batches(shape_.n_trees, [&](int64_t first, int64_t rows) {
      number(by, first, rows, ids.data());
      fn(ids.data(), rows, out.data() + (first * columns));
    });
    return out;
  }

  const raft::handle_t& handle_;
  cuda::stream_ref stream_;
  forest& forest_;
  forest_shape shape_;
  matrix<T, int64_t> x_;
  int64_t row_limit_;
  int64_t shared_values_;
};

}  // namespace cumlrkt::ensemble
