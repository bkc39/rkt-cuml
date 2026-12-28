#pragma once

#include <cstdint>
#include <cuml/ensemble/randomforest.hpp>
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
};

template <typename T>
training<T, int32_t> checked_classification(const raft::handle_t& handle,
                                            const fit_views& views,
                                            int32_t n_classes, bool balanced,
                                            const forest_options& options);

}  // namespace cumlrkt::ensemble
