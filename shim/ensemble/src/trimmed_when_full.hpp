#pragma once

#include <raft/core/handle.hpp>
#include <rmm/error.hpp>
#include <utility>

#include "cumlrkt/support.hpp"
#include "fit_turn.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::ensemble {

// raft's pool would keep what was freed on the way out.
template <typename Run>
void trimmed_when_full(const raft::handle_t& handle, Run&& run) {
  try {
    std::forward<Run>(run)();
  } catch (const rmm::bad_alloc&) {
    settle(handle);
    trim_outside_fits(raftrkt::device_of(handle));
    throw;
  }
}

}  // namespace cumlrkt::ensemble
