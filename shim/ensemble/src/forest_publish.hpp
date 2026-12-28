#pragma once

#include <cstdint>
#include <memory>
#include <raft/core/handle.hpp>
#include <utility>

#include "cumlrkt/model.hpp"
#include "forest_model.hpp"
#include "raftrkt/deposit.h"
#include "raftrkt/error.hpp"

namespace cumlrkt::ensemble {

// Where a C entry's caller wants a new forest's facts.
struct forest_facts {
  int32_t* dtype;
  int32_t* task;
  int64_t* n_trees;
  int64_t* n_features;
  int64_t* n_outputs;
  int64_t* leaf_size;
  int64_t* opaque_bytes;
};

inline void publish_forest(rr_deposit* out, const raft::handle_t& handle,
                           std::unique_ptr<forest>&& made,
                           const forest_facts& into) {
  using raftrkt::require;
  const forest_shape& shape = made->shape();
  *require(into.dtype, "dtype") = shape.dtype;
  *require(into.task, "task") = shape.task;
  *require(into.n_trees, "n-trees") = shape.n_trees;
  *require(into.n_features, "n-features") = shape.n_features;
  *require(into.n_outputs, "n-outputs") = shape.n_outputs;
  *require(into.leaf_size, "leaf-size") = shape.leaf_size;
  *require(into.opaque_bytes, "opaque-bytes") = made->opaque_bytes();
  publish_model(out, "model", handle, std::move(made));
}

}  // namespace cumlrkt::ensemble
