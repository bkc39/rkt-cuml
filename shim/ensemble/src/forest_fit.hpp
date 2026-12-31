#pragma once

#include <treelite/c_api.h>
#include <treelite/tree.h>

#include <cstddef>
#include <cuda/stream>
#include <cuml/ensemble/randomforest.hpp>
#include <memory>
#include <raft/core/handle.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <rmm/cuda_stream_pool.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "cumlrkt/support.hpp"
#include "fit_turn.hpp"
#include "forest_fit_checks.hpp"
#include "forest_fit_trial.hpp"
#include "forest_targets.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::ensemble {

template <typename T>
struct fitted {
  std::unique_ptr<treelite::Model> model;
  std::vector<T> importances;
  // Which rows each tree drew, a tree after another; empty unless asked for.
  buffer<bool> drawn;
};

inline raft::handle_t with_streams(const raft::handle_t& handle,
                                   int64_t streams) {
  raft::handle_t own(handle);
  raft::resource::set_cuda_stream_pool(own,
                                       std::make_shared<rmm::cuda_stream_pool>(
                                           static_cast<std::size_t>(streams)));
  return own;
}

template <typename T, typename L>
buffer<T> centred_targets(const raft::handle_t& handle,
                          const training<T, L>& t) {
  const cuda::stream_ref stream = stream_of(handle);
  buffer<T> centred = scratch<T>(t.centre ? t.size.n : 0, stream);
  if constexpr (std::is_same_v<T, L>) {
    if (t.centre) {
      centre_targets<T>(
          {.y = t.targets,
           .weights = t.weights.is_empty() ? nullptr : t.weights.data(),
           .n = t.size.n,
           .weight_sum = 1,
           .summed = false,
           .centre = *t.centre},
          centred.data(), stream);
      settle(handle);
    }
  }
  return centred;
}

// Of a forest of one output.
template <typename T>
void add_to_leaves(treelite::Model& model, T centre) {
  for (auto& tree :
       std::get<treelite::ModelPreset<T, T>>(model.variant_).trees) {
    for (int node = 0; node < tree.num_nodes; ++node) {
      if (tree.IsLeaf(node)) {
        tree.SetLeaf(node, tree.LeafValue(node) + centre);
      }
    }
  }
}

// libcuml grows the trees in an OpenMP region that catches nothing
// (randomforest.cuh:518): whatever it throws there ends the process. Returns
// which rows each tree drew.
template <typename T, typename L>
buffer<bool> run_region(const raft::handle_t& handle, const training<T, L>& t,
                        TreeliteModelHandle* model, T* importances) {
  const buffer<T> centred = centred_targets(handle, t);
  buffer<bool> drawn = scratch<bool>(marks(t.size), stream_of(handle));
  settle(handle);
  bool* const marked = drawn.is_empty() ? nullptr : drawn.data();
  // cuML declares its inputs mutable and reads them alone.
  T* const x = const_cast<T*>(t.x);
  const double* const weights =
      t.weights.is_empty() ? nullptr : t.weights.data();
  const auto n = static_cast<int>(t.size.n);
  const auto d = static_cast<int>(t.size.d);
  constexpr auto level = rapids_logger::level_enum::warn;
  if constexpr (std::is_integral_v<L>) {
    L* const targets = const_cast<L*>(t.targets);
    ML::fit_treelite(handle, model, x, n, d, targets,
                     static_cast<int>(t.size.outputs), t.params, marked,
                     importances, level, weights, t.row_major);
  } else {
    L* const targets =
        t.centre ? const_cast<L*>(centred.data()) : const_cast<L*>(t.targets);
    ML::fit_treelite(handle, model, x, n, d, targets, t.params, marked,
                     importances, level, weights, t.row_major);
  }
  return drawn;
}

template <typename T, typename L>
fitted<T> grow(
    const raft::handle_t& handle, const training<T, L>& t,
    const host_resource& pinned = rmm::mr::pinned_host_memory_resource{}) {
  const raft::handle_t own = with_streams(handle, t.size.streams);
  fitted<T> out{nullptr, std::vector<T>(static_cast<std::size_t>(t.size.d)),
                scratch<bool>(0, stream_of(handle))};
  TreeliteModelHandle model = nullptr;
  require_room(own, t.size, pinned);
  out.drawn = run_region(own, t, &model, out.importances.data());
  out.model.reset(static_cast<treelite::Model*>(model));
  settle_streams(own, t.size.streams);
  if (t.centre) {
    add_to_leaves(*out.model, *t.centre);
  }
  return out;
}

// Runs what allocates, and gives the pool's memory back once it has freed all
// that it held, whether it returns or throws.
template <typename Run>
auto then_trimmed(const raft::handle_t& handle, Run&& run) {
  const auto trim = [&] {
    settle(handle);
    trim_pool();
  };
  auto out = [&] {
    try {
      return std::forward<Run>(run)();
    } catch (...) {
      trim();
      throw;
    }
  }();
  trim();
  return out;
}

// One fit at a time on a device, from its first check to its last allocation:
// whatever another fit allocates, its checks included, could be the memory that
// this one's trial found.
template <typename Check, typename Publish>
void fit_alone(
    const raft::handle_t& handle, Check&& check, Publish&& publish,
    const host_resource& pinned = rmm::mr::pinned_host_memory_resource{}) {
  const fitting alone(raftrkt::device_of(handle));
  auto grown = then_trimmed(handle, [&] {
    const auto checked = std::forward<Check>(check)();
    return grow(handle, checked, pinned);
  });
  std::forward<Publish>(publish)(std::move(grown));
}

}  // namespace cumlrkt::ensemble
