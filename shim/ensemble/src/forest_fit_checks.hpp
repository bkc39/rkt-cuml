#pragma once

#include <cstdint>
#include <cuml/ensemble/randomforest.hpp>
#include <format>
#include <optional>
#include <raft/core/handle.hpp>

#include "cumlrkt/support.hpp"
#include "forest_fit_footprint.hpp"
#include "forest_options.hpp"
#include "raftrkt/array.h"

namespace cumlrkt::ensemble {

struct fit_views {
  const rr_view* x;
  const rr_view* targets;
  const rr_view* sample_weight;
  // Null for a regression.
  const rr_view* class_weight;
};

// What libcuml's fit reads, checked: it may enter the region.
template <typename T, typename L>
struct training {
  const T* x;
  const L* targets;
  bool row_major;
  // Empty for equal weights.
  buffer<double> weights;
  ML::RF_params params;
  forest_size size;
  // What a regression's targets are to be less, and its leaves more.
  std::optional<T> centre;
};

// Balanced weights that this class has none to share. Its label is the
// caller's to name.
class empty_class : public logic_error {
 public:
  explicit empty_class(int32_t code)
      : logic_error(std::format("y: class {} has no weight", code)),
        code_(code) {}
  [[nodiscard]] int32_t code() const noexcept {
    return code_;
  }

 private:
  int32_t code_;
};

template <typename T>
training<T, int32_t> checked_classification(const raft::handle_t& handle,
                                            const fit_views& views,
                                            int32_t n_classes, bool balanced,
                                            const forest_options& options);

template <typename T>
training<T, T> checked_regression(const raft::handle_t& handle,
                                  const fit_views& views,
                                  const forest_options& options);

}  // namespace cumlrkt::ensemble
