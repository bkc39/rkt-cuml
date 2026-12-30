#include "forest_fit_checks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda/stream>
#include <format>
#include <limits>
#include <numeric>
#include <optional>
#include <raft/core/handle.hpp>
#include <type_traits>
#include <utility>
#include <vector>

#include "cumlrkt/limits.hpp"
#include "cumlrkt/rows.hpp"
#include "cumlrkt/support.hpp"
#include "cumlrkt/vectors.hpp"
#include "device_leaves.hpp"
#include "forest_fit_footprint.hpp"
#include "forest_fit_host.hpp"
#include "forest_options.hpp"
#include "forest_target_checks.hpp"
#include "forest_targets.hpp"
#include "forest_weights.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::ensemble {

namespace {

// Past 2^24 a float32 of the column count can exceed it, and then cuML samples
// more columns than X has.
constexpr int64_t most_forest_columns = 1 << 24;

template <typename T>
struct features {
  const T* x;
  int64_t n;
  int64_t d;
  bool row_major;
};

template <typename T>
features<T> features_of(const rr_view* view) {
  using raftrkt::layout;
  const rr_view& v = *raftrkt::require(view, "X");
  if (v.rank == 2) {
    require_some("X", "row", v.shape[0]);
    require_some("X", "column", v.shape[1]);
  }
  const bool row_major = !raftrkt::has_layout(v, layout::col_major);
  const T* x = raftrkt::matrix_data<T>(
      view, "X", row_major ? layout::row_major : layout::col_major);
  require_rows(v.shape[0]);
  if (v.shape[1] > most_forest_columns) {
    throw logic_error(std::format("X: expected at most {} columns, got {}",
                                  most_forest_columns, v.shape[1]));
  }
  return {x, v.shape[0], v.shape[1], row_major};
}

template <typename T>
void require_finite_features(const features<T>& f, cuda::stream_ref stream) {
  const int64_t i = first_non_finite(f.x, f.n * f.d, stream);
  if (i >= 0) {
    throw logic_error(std::format(
        "X: row {}, column {}: expected a finite value, got {}",
        f.row_major ? i / f.d : i % f.n, f.row_major ? i % f.d : i / f.n,
        printed(static_cast<double>(read_one(f.x, i, stream)))));
  }
}

template <typename T>
const T* weights_of(const rr_view* view, int64_t n) {
  return view == nullptr ? nullptr
                         : raftrkt::vector_data<T>(view, "sample-weight", n);
}

void require_codes(const int32_t* codes, int64_t n, int64_t k,
                   cuda::stream_ref stream) {
  const int64_t i = first_code_outside(codes, n, k, stream);
  if (i >= 0) {
    throw logic_error(
        std::format("y: row {}: expected a class code from 0 to {}, got {}", i,
                    k - 1, read_one(codes, i, stream)));
  }
}

std::vector<double> given_class_weights(const double* given, int64_t k,
                                        cuda::stream_ref stream) {
  std::vector<double> weights;
  weights.reserve(static_cast<std::size_t>(k));
  for (int64_t c = 0; c < k; ++c) {
    const double w = read_one(given, c, stream);
    if (!std::isfinite(w) || w <= 0) {
      throw logic_error(std::format(
          "class-weight: class {}: expected a finite positive value, got {}", c,
          printed(w)));
    }
    weights.push_back(w);
  }
  return weights;
}

// As Python has it: all the weight over k times the class's own.
template <typename T>
std::vector<double> balanced_class_weights(const T* w, const int32_t* codes,
                                           int64_t n, int64_t k,
                                           cuda::stream_ref stream) {
  std::vector<double> weights = class_totals(w, codes, n, k, stream);
  const double all = std::accumulate(weights.begin(), weights.end(), 0.0);
  if (!std::isfinite(all)) {
    throw logic_error(
        "sample-weight: the weights' sum overflows float64; rescale them");
  }
  for (std::size_t c = 0; c < weights.size(); ++c) {
    if (!(weights[c] > 0)) {
      throw empty_class(static_cast<int32_t>(c));
    }
    const auto classes = static_cast<double>(k);
    const double share = classes * weights[c];
    weights[c] =
        std::isfinite(share) ? all / share : all / classes / weights[c];
  }
  return weights;
}

template <typename T>
void require_folded(const T* own, const double* w, int64_t n,
                    cuda::stream_ref stream) {
  const int64_t vanished = first_vanished(own, w, n, stream);
  if (vanished >= 0) {
    throw logic_error(
        std::format("class-weight: row {}: the weight times its class weight "
                    "is 0 in float64; rescale the class weights",
                    vanished));
  }
  const int64_t i = first_non_finite(w, n, stream);
  if (i >= 0) {
    throw logic_error(
        std::format("class-weight: row {}: the weight times its class weight "
                    "overflows float64; rescale the class weights",
                    i));
  }
}

// The weights that cuML gets. A class weight of 1 for every class is none, as
// in Python: the forest is the same and the fit takes less memory.
template <typename T>
buffer<double> weights_for(const T* own, const int32_t* codes,
                           const std::vector<double>& by_class, int64_t n,
                           cuda::stream_ref stream) {
  const bool folds =
      std::ranges::any_of(by_class, [](double w) { return w != 1; });
  if (own == nullptr && !folds) {
    return scratch<double>(0, stream);
  }
  buffer<double> weights = scratch<double>(n, stream);
  const buffer<double> on_gpu = copied(by_class, stream);
  fold_weights(own, codes, folds ? on_gpu.data() : nullptr, n, weights.data(),
               stream);
  require_folded(own, weights.data(), n, stream);
  return weights;
}

template <typename T>
bool well_scaled(double w) {
  const auto v = static_cast<T>(w);
  return std::isnormal(v) && std::isnormal(1 / v);
}

// The impurities are quotients of sums of weights, taken in T.
template <typename T>
bool keeps_impurities(const weight_profile& w) {
  return well_scaled<T>(w.sum) && well_scaled<T>(w.least_positive) &&
         std::isnormal(static_cast<T>(w.least_positive) /
                       static_cast<T>(w.sum));
}

template <typename T>
void require_scale(const weight_profile& w, bool bootstrap, const char* name) {
  // The bootstrap draws below the sum, which rounds up to it if subnormal, and
  // cuML adds the weights in another order, which may round up past ours.
  constexpr double most_sum = std::numeric_limits<double>::max() / 2;
  if (!std::isnormal(w.sum) || w.sum > most_sum) {
    throw logic_error(std::format("{}: the weights add up to {}; rescale them",
                                  name, printed(w.sum)));
  }
  if (!bootstrap && !keeps_impurities<T>(w)) {
    throw logic_error(std::format(
        "{}: weights from {} that add up to {} lose their impurities in {}; "
        "rescale them",
        name, printed(w.least_positive), printed(w.sum),
        raftrkt::dtype_name(raftrkt::dtype_code<T>)));
  }
}

// Every row counts as 1 where there are no weights.
template <typename T>
weight_profile scaled_profile(const buffer<double>& weights, int64_t n,
                              bool bootstrap, const char* name,
                              cuda::stream_ref stream) {
  if (weights.is_empty()) {
    return {static_cast<double>(n), 1, n};
  }
  const weight_profile profile = profile_of(weights.data(), n, stream);
  require_scale<T>(profile, bootstrap, name);
  return profile;
}

// What each tree trains on: its draws, or the rows of positive weight.
struct tree_rows {
  float ratio;
  int64_t count;
};

tree_rows rows_for(const forest_options& options, int64_t n,
                   const weight_profile& w) {
  if (!options.bootstrap) {
    return {1, w.positive};
  }
  const float ratio = rows_ratio(static_cast<float>(options.max_samples), n);
  const int64_t rows = drawn_rows(ratio, n);
  if (rows < 1) {
    throw logic_error(std::format("max-samples: {} of {} rows is none",
                                  printed(options.max_samples), n));
  }
  return {ratio, rows};
}

// Nodes of a batch hold disjoint rows, min-samples-split or more each.
int64_t nodes_at_once(const forest_options& options, int64_t rows) {
  constexpr int64_t best_first = 2;
  const int64_t most =
      std::max(int64_t{1}, std::min(int64_t{options.max_batch_size},
                                    rows / options.min_samples_split));
  return options.max_leaf_nodes == no_limit ? most : std::min(most, best_first);
}

int64_t most_leaves(const forest_options& options, int64_t rows) {
  constexpr int32_t every_level = 31;
  int64_t leaves = std::max(int64_t{1}, rows / options.min_samples_leaf);
  if (options.max_depth != no_limit && options.max_depth < every_level) {
    leaves = std::min(leaves, int64_t{1} << options.max_depth);
  }
  return options.max_leaf_nodes == no_limit
             ? leaves
             : std::min(leaves, int64_t{options.max_leaf_nodes});
}

// cuML indexes these products with an int.
void require_int_offsets(const forest_size& s) {
  if (product({s.bins, s.outputs}) > most_index) {
    throw logic_error(
        std::format("n-bins: {} bins of {} classes are more than {} counts",
                    s.bins, s.outputs, most_index));
  }
  if (product({leaf_batch(s), s.outputs}) > most_index) {
    throw logic_error(std::format(
        "max-batch-size: {} nodes of {} classes at once are more than {} "
        "values",
        leaf_batch(s), s.outputs, most_index));
  }
}

template <typename L>
constexpr int64_t bytes_of_a_bin(bool sums_weights) {
  if constexpr (std::is_floating_point_v<L>) {
    return sums_weights ? target_sum_and_weight_bytes : target_sum_bytes;
  } else {
    return sums_weights ? count_and_weight_bytes : count_bytes;
  }
}

// The data are checked, and the options but for what depends on the rows.
template <typename T, typename L>
training<T, L> training_on(const raft::handle_t& handle, const features<T>& f,
                           const L* targets, int64_t outputs,
                           buffer<double> weights, const tree_rows& rows,
                           const forest_options& options, float columns,
                           std::optional<T> centre = std::nullopt) {
  constexpr forest_task task = std::is_floating_point_v<L>
                                   ? forest_task::regression
                                   : forest_task::classification;
  const tree_grid grid{.bins = std::min(int64_t{options.n_bins}, f.n),
                       .batch = nodes_at_once(options, rows.count),
                       .columns_ratio = columns,
                       .rows_ratio = rows.ratio};
  const ML::RF_params params =
      forest_params(options, task, grid, raftrkt::device_of(handle));
  const bool weighted = !weights.is_empty();
  const forest_size size{
      .n = f.n,
      .d = f.d,
      .outputs = outputs,
      .rows = rows.count,
      .rows_held = options.bootstrap ? rows.count : f.n,
      .columns = sampled_columns(columns, f.d),
      .bins = grid.bins,
      .batch = grid.batch,
      .streams = params.n_streams,
      .leaves = most_leaves(options, rows.count),
      .value_bytes = sizeof(T),
      .bin_bytes = bytes_of_a_bin<L>(weighted && !options.bootstrap),
      .weighted_draws = weighted && options.bootstrap,
      .copied_targets = centre.has_value()};
  require_int_offsets(size);
  return {f.x, targets, f.row_major, std::move(weights), params, size, centre};
}

}  // namespace

template <typename T>
training<T, int32_t> checked_classification(const raft::handle_t& handle,
                                            const fit_views& views,
                                            int32_t n_classes, bool balanced,
                                            const forest_options& options) {
  const cuda::stream_ref stream = stream_of(handle);
  const features<T> f = features_of<T>(views.x);
  const auto* codes = raftrkt::vector_data<int32_t>(views.targets, "y", f.n);
  const T* own = weights_of<T>(views.sample_weight, f.n);
  require_at_least("n-classes", n_classes, 2);
  const int64_t k = n_classes;
  const double* class_weight =
      views.class_weight == nullptr
          ? nullptr
          : raftrkt::vector_data<double>(views.class_weight, "class-weight", k);
  if (balanced && class_weight != nullptr) {
    throw logic_error("class-weight: expected none with balanced");
  }
  require_options(options, forest_task::classification);
  const float ratio = columns_ratio(options, f.d);
  require_host_room<T, int32_t>({.trees = options.n_estimators, .outputs = k});

  require_codes(codes, f.n, k, stream);
  require_finite_features(f, stream);
  if (own != nullptr) {
    static_cast<void>(require_sample_weights(own, f.n, stream));
  }
  std::vector<double> by_class;
  if (balanced) {
    by_class = balanced_class_weights(own, codes, f.n, k, stream);
  } else if (class_weight != nullptr) {
    by_class = given_class_weights(class_weight, k, stream);
  }
  buffer<double> weights = weights_for(own, codes, by_class, f.n, stream);
  const weight_profile profile = scaled_profile<T>(
      weights, f.n, options.bootstrap,
      own == nullptr ? "class-weight" : "sample-weight", stream);
  const tree_rows rows = rows_for(options, f.n, profile);
  return training_on(handle, f, codes, k, std::move(weights), rows, options,
                     ratio);
}

template <typename T>
training<T, T> checked_regression(const raft::handle_t& handle,
                                  const fit_views& views,
                                  const forest_options& options) {
  const cuda::stream_ref stream = stream_of(handle);
  const features<T> f = features_of<T>(views.x);
  const T* y = raftrkt::vector_data<T>(views.targets, "y", f.n);
  const T* own = weights_of<T>(views.sample_weight, f.n);
  require_options(options, forest_task::regression);
  const float ratio = columns_ratio(options, f.d);
  require_host_room<T, T>({.trees = options.n_estimators, .outputs = 1});

  require_finite_elements("y", y, f.n, stream);
  require_finite_features(f, stream);
  if (own != nullptr) {
    static_cast<void>(require_sample_weights(own, f.n, stream));
  }
  buffer<double> weights = weights_for(own, nullptr, {}, f.n, stream);
  const weight_profile profile = scaled_profile<T>(
      weights, f.n, options.bootstrap, "sample-weight", stream);
  const tree_rows rows = rows_for(options, f.n, profile);
  const bool summed = !weights.is_empty() && !options.bootstrap;
  const std::optional<T> centre =
      checked_centre<T>({y, weights.is_empty() ? nullptr : weights.data(), f.n,
                         profile.sum, summed},
                        {summed ? profile.sum : static_cast<double>(rows.count),
                         summed ? profile.least_positive : 1, rows.count},
                        options, stream);
  return training_on(handle, f, y, 1, std::move(weights), rows, options, ratio,
                     centre);
}

template training<float, int32_t> checked_classification(const raft::handle_t&,
                                                         const fit_views&,
                                                         int32_t, bool,
                                                         const forest_options&);
template training<double, int32_t> checked_classification(
    const raft::handle_t&, const fit_views&, int32_t, bool,
    const forest_options&);
template training<float, float> checked_regression(const raft::handle_t&,
                                                   const fit_views&,
                                                   const forest_options&);
template training<double, double> checked_regression(const raft::handle_t&,
                                                     const fit_views&,
                                                     const forest_options&);

}  // namespace cumlrkt::ensemble
