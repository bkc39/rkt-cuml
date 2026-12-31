#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <raft/core/handle.hpp>
#include <type_traits>
#include <utility>

#include "cumlrkt/model.hpp"
#include "cumlrkt/support.hpp"
#include "device_leaves.hpp"
#include "forest_features.hpp"
#include "forest_fit.hpp"
#include "forest_fit_checks.hpp"
#include "forest_model.hpp"
#include "forest_oob.hpp"
#include "raftrkt/array.h"
#include "raftrkt/deposit.h"
#include "raftrkt/deposit.hpp"
#include "raftrkt/error.hpp"
#include "raftrkt/view.hpp"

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

// Where a fit's caller wants its results. oob and oob_value are null unless it
// asked for them.
struct fit_results {
  rr_deposit* model;
  rr_deposit* importances;
  rr_deposit* oob;
  double* oob_value;
  forest_facts facts;
};

// Before the fit, which may take long.
inline fit_results checked_results(const fit_results& asked, bool scored) {
  using raftrkt::require;
  return {
      require(asked.model, "model"), require(asked.importances, "importances"),
      scored ? require(asked.oob, "oob") : nullptr,
      scored ? require(asked.oob_value, "oob_value") : nullptr, asked.facts};
}

// A regression's answers are a vector, and a classification's a matrix.
template <typename L>
void publish_out_of_bag(const raft::handle_t& handle, oob_result&& found,
                        int64_t outputs, const fit_results& into) {
  auto held = std::make_unique<buffer<double>>(std::move(found.answers));
  const auto count = static_cast<int64_t>(held->size());
  const rr_view region =
      std::is_integral_v<L>
          ? raftrkt::region(held->data(), count / outputs, outputs,
                            raftrkt::layout::row_major)
          : raftrkt::region(held->data(), count);
  raftrkt::deposit(into.oob, "oob", handle, std::move(held), {region});
  *into.oob_value = found.score;
}

// L is the type of the targets in views. Whatever can fail comes before the
// first result.
template <typename L, typename T>
void publish_fitted(const raft::handle_t& handle, fitted<T>&& grown,
                    const fit_views& views, const fit_results& into) {
  auto made = std::make_unique<forest>(handle, std::move(grown.model));
  const int64_t outputs = made->shape().n_outputs;
  std::optional<oob_result> found;
  if (into.oob != nullptr) {
    found = then_trimmed(handle, [&] {
      const features<T> x = features_of<T>(views.x);
      const L* targets = raftrkt::vector_data<L>(views.targets, "y", x.n);
      return out_of_bag(handle, *made, x, targets, std::move(grown.drawn));
    });
  }
  auto held =
      std::make_unique<buffer<T>>(copied(grown.importances, stream_of(handle)));
  const rr_view region = raftrkt::region(*held);
  publish_forest(into.model, handle, std::move(made), into.facts);
  raftrkt::deposit(into.importances, "importances", handle, std::move(held),
                   {region});
  if (found) {
    publish_out_of_bag<L>(handle, std::move(*found), outputs, into);
  }
}

}  // namespace cumlrkt::ensemble
