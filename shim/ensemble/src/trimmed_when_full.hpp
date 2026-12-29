#pragma once

#include <mutex>
#include <raft/core/handle.hpp>
#include <rmm/error.hpp>
#include <utility>

#include "cumlrkt/support.hpp"
#include "forest_fit.hpp"
#include "forest_fit_trial.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::ensemble {

// raft's pool would keep what was freed on the way out. But a fit's trial
// counts on what the pool has, and trims it itself at its end.
template <typename Run>
void trimmed_when_full(const raft::handle_t& handle, Run&& run) {
  try {
    std::forward<Run>(run)();
  } catch (const rmm::bad_alloc&) {
    settle(handle);
    const std::unique_lock<std::mutex> no_fit(
        fit_lock(raftrkt::device_of(handle)), std::try_to_lock);
    if (no_fit.owns_lock()) {
      trim_pool();
    }
    throw;
  }
}

}  // namespace cumlrkt::ensemble
