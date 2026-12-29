#pragma once

#include <cstdint>
#include <memory>
#include <raft/core/handle.hpp>
#include <utility>

#include "cumlrkt/support.hpp"
#include "raftrkt/deposit.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::ensemble {

template <typename T>
void publish_rows(const raft::handle_t& handle, buffer<T>&& values,
                  int64_t rows, int64_t columns, rr_deposit* out) {
  auto owner = std::make_unique<buffer<T>>(std::move(values));
  const rr_view region =
      raftrkt::region(owner->data(), rows, columns, raftrkt::layout::row_major);
  settle(handle);
  raftrkt::deposit(out, "out", handle, std::move(owner), {region});
}

}  // namespace cumlrkt::ensemble
