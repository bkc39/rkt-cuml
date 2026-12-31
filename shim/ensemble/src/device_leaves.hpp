#pragma once

#include <cuda_runtime_api.h>
#include <treelite/tree.h>

#include <cstdint>
#include <cuda/stream>
#include <nvforest/constants.hpp>
#include <nvforest/treelite_importer.hpp>
#include <vector>

#include "cumlrkt/support.hpp"
#include "forest_leaf_table.hpp"
#include "forest_leaves.hpp"
#include "forest_limits.hpp"
#include "forest_scan.hpp"
#include "raftrkt/error.hpp"

namespace cumlrkt::ensemble {

template <typename T>
buffer<T> copied(const std::vector<T>& host, cuda::stream_ref stream) {
  buffer<T> device = scratch<T>(static_cast<int64_t>(host.size()), stream);
  raftrkt::cuda_check(
      cudaMemcpyAsync(device.data(), host.data(), host.size() * sizeof(T),
                      cudaMemcpyHostToDevice, stream.get()),
      "cudaMemcpyAsync");
  raftrkt::cuda_check(cudaStreamSynchronize(stream.get()),
                      "cudaStreamSynchronize");
  return device;
}

// Whether some output of the forest is too wide for nvForest to sum.
inline bool needs_device_leaves(const forest_shape& shape,
                                int64_t shared_values) {
  using nvforest::infer_kind;
  return !fits_shared_memory(infer_kind::default_kind,
                             {shape.n_features, shape.n_outputs},
                             shared_values) ||
         !fits_shared_memory(infer_kind::per_tree,
                             {shape.n_features, shape.per_tree_outputs()},
                             shared_values);
}

// A forest's leaves on the device, and how its importer has them added up.
template <typename T>
class device_leaves {
 public:
  device_leaves(const treelite::Model& model, const forest_shape& shape,
                cuda::stream_ref stream)
      : device_leaves(leaves_of<T>(model, shape.leaf_size), model, shape,
                      stream) {}

  [[nodiscard]] leaf_values<T> view() const {
    return {roots_.data(), leaves_.data(), values_.data(),
            static_cast<int64_t>(roots_.size()), leaf_size_};
  }
  [[nodiscard]] aggregation<T> how() const {
    return {.base_scores = base_scores_.data(),
            .outputs = outputs_,
            .average_factor = average_factor_,
            .constant = static_cast<T>(postprocessor_.constant),
            .row = postprocessor_.row,
            .element = postprocessor_.element};
  }

 private:
  using importer = nvforest::treelite_importer<nvforest::preferred_tree_layout>;

  device_leaves(const leaf_table<T>& table, const treelite::Model& model,
                const forest_shape& shape, cuda::stream_ref stream)
      : roots_(copied(table.roots, stream)),
        leaves_(copied(table.leaves, stream)),
        values_(copied(table.values, stream)),
        base_scores_(copied(base_scores_of(model, shape), stream)),
        outputs_(shape.n_outputs),
        leaf_size_(shape.leaf_size),
        average_factor_(static_cast<T>(importer{}.get_average_factor(model))),
        postprocessor_(importer{}.get_postproc_params(model)) {}

  // Treelite may write more base scores than the forest has outputs.
  static std::vector<T> base_scores_of(const treelite::Model& model,
                                       const forest_shape& shape) {
    const std::vector<double> bias = importer{}.get_bias(model);
    return {bias.begin(), bias.begin() + shape.n_outputs};
  }

  buffer<int64_t> roots_;
  buffer<int64_t> leaves_;
  buffer<T> values_;
  buffer<T> base_scores_;
  int64_t outputs_;
  int64_t leaf_size_;
  T average_factor_;
  nvforest::detail::postproc_params_t postprocessor_;
};

}  // namespace cumlrkt::ensemble
