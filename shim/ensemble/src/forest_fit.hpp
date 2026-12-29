#pragma once

#include <treelite/c_api.h>
#include <treelite/tree.h>

#include <array>
#include <cstddef>
#include <cuml/ensemble/randomforest.hpp>
#include <memory>
#include <mutex>
#include <raft/core/handle.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <rmm/cuda_stream_pool.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <type_traits>
#include <utility>
#include <vector>

#include "cumlrkt/support.hpp"
#include "forest_fit_checks.hpp"
#include "forest_fit_trial.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::ensemble {

template <typename T>
struct fitted {
  std::unique_ptr<treelite::Model> model;
  std::vector<T> importances;
};

// A mutex has a trivial destructor, so a job may still wait on one at exit.
inline std::mutex& fit_lock(int device) {
  constexpr std::size_t most_devices = 64;
  static std::array<std::mutex, most_devices> locks;
  return locks.at(static_cast<std::size_t>(device) % most_devices);
}

inline raft::handle_t with_streams(const raft::handle_t& handle,
                                   int64_t streams) {
  raft::handle_t own(handle);
  raft::resource::set_cuda_stream_pool(own,
                                       std::make_shared<rmm::cuda_stream_pool>(
                                           static_cast<std::size_t>(streams)));
  return own;
}

// libcuml grows the trees in an OpenMP region that catches nothing
// (randomforest.cuh:518): whatever it throws there ends the process.
template <typename T, typename L>
void run_region(const raft::handle_t& handle, const training<T, L>& t,
                TreeliteModelHandle* model, T* importances) {
  // cuML declares its inputs mutable and reads them alone.
  T* const x = const_cast<T*>(t.x);
  L* const targets = const_cast<L*>(t.targets);
  const double* const weights =
      t.weights.is_empty() ? nullptr : t.weights.data();
  const auto n = static_cast<int>(t.size.n);
  const auto d = static_cast<int>(t.size.d);
  constexpr auto level = rapids_logger::level_enum::warn;
  if constexpr (std::is_integral_v<L>) {
    ML::fit_treelite(handle, model, x, n, d, targets,
                     static_cast<int>(t.size.outputs), t.params, nullptr,
                     importances, level, weights, t.row_major);
  } else {
    ML::fit_treelite(handle, model, x, n, d, targets, t.params, nullptr,
                     importances, level, weights, t.row_major);
  }
}

template <typename T, typename L>
fitted<T> grow(
    const raft::handle_t& handle, const training<T, L>& t,
    const host_resource& pinned = rmm::mr::pinned_host_memory_resource{}) {
  const raft::handle_t own = with_streams(handle, t.size.streams);
  fitted<T> out{nullptr, std::vector<T>(static_cast<std::size_t>(t.size.d))};
  TreeliteModelHandle model = nullptr;
  require_room(own, t.size, pinned);
  run_region(own, t, &model, out.importances.data());
  out.model.reset(static_cast<treelite::Model*>(model));
  settle_streams(own, t.size.streams);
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
  const std::lock_guard<std::mutex> alone{fit_lock(raftrkt::device_of(handle))};
  auto grown = then_trimmed(handle, [&] {
    const auto checked = std::forward<Check>(check)();
    return grow(handle, checked, pinned);
  });
  std::forward<Publish>(publish)(std::move(grown));
}

}  // namespace cumlrkt::ensemble
