#pragma once

#include <cuda_runtime_api.h>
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
#include <type_traits>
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

// Two fits at once could each pass a trial that only one of them fits.
inline std::mutex& fit_lock(int device) {
  constexpr std::size_t most_devices = 64;
  static std::array<std::mutex, most_devices> locks;
  return locks.at(static_cast<std::size_t>(device) % most_devices);
}

inline raft::handle_t with_streams(const raft::handle_t& handle,
                                   int64_t streams) {
  raft::handle_t own(handle);
  raft::resource::set_cuda_stream_pool(
      own, std::make_shared<rmm::cuda_stream_pool>(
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
  const double* const weights = t.weights.is_empty() ? nullptr
                                                     : t.weights.data();
  const auto n = static_cast<int>(t.size.n);
  const auto d = static_cast<int>(t.size.d);
  constexpr auto level = rapids_logger::level_enum::warn;
  // It takes an error that another call left on this thread for its own.
  static_cast<void>(cudaGetLastError());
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
fitted<T> grow(const raft::handle_t& handle, const training<T, L>& t) {
  const raft::handle_t own = with_streams(handle, t.size.streams);
  fitted<T> out{nullptr,
                std::vector<T>(static_cast<std::size_t>(t.size.d))};
  TreeliteModelHandle model = nullptr;
  const std::lock_guard<std::mutex> alone{fit_lock(raftrkt::device_of(handle))};
  require_room(own, t.size);
  run_region(own, t, &model, out.importances.data());
  out.model.reset(static_cast<treelite::Model*>(model));
  return out;
}

}  // namespace cumlrkt::ensemble
