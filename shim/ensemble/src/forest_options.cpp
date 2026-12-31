#include "forest_options.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cuml/ensemble/randomforest.hpp>
#include <format>
#include <limits>

#include "cumlrkt/ensemble.h"
#include "cumlrkt/limits.hpp"
#include "cumlrkt/support.hpp"

namespace cumlrkt::ensemble {

namespace {

constexpr int32_t most_bins = 1024;

// Of its own task alone: cuML's region takes a criterion of the other for a
// reason to throw.
ML::CRITERION criterion_of(int32_t code, forest_task task) {
  struct known {
    int32_t code;
    forest_task task;
    ML::CRITERION criterion;
  };
  using enum forest_task;
  constexpr std::array table{
      known{CUML_ENSEMBLE_CRITERION_GINI, classification, ML::GINI},
      known{CUML_ENSEMBLE_CRITERION_ENTROPY, classification, ML::ENTROPY},
      known{CUML_ENSEMBLE_CRITERION_MSE, regression, ML::MSE},
      known{CUML_ENSEMBLE_CRITERION_POISSON, regression, ML::POISSON},
      known{CUML_ENSEMBLE_CRITERION_GAMMA, regression, ML::GAMMA},
      known{CUML_ENSEMBLE_CRITERION_INVERSE_GAUSSIAN, regression,
            ML::INVERSE_GAUSSIAN}};
  const auto* const found = std::ranges::find_if(table, [&](const known& row) {
    return row.code == code && row.task == task;
  });
  if (found == table.end()) {
    throw logic_error(std::format("split-criterion: unknown code {}", code));
  }
  return found->criterion;
}

void require_limit(const char* name, int32_t got, int32_t least) {
  if (got != no_limit && got < least) {
    throw logic_error(
        std::format("{}: expected at least {}, or {} for no limit, got {}",
                    name, least, no_limit, got));
  }
}

void require_share(const char* name, double got) {
  require_positive<float>(name, got);
  if (got > 1) {
    throw logic_error(
        std::format("{}: expected at most 1, got {}", name, printed(got)));
  }
}

void require_max_samples(const forest_options& options) {
  require_share("max-samples", options.max_samples);
  if (!options.bootstrap && options.max_samples != 1) {
    throw logic_error("max-samples: given without bootstrap; expected 1.0");
  }
}

void require_max_features(const forest_options& options) {
  constexpr const char* name = "max-features";
  if (options.max_features_mode == CUML_ENSEMBLE_MAX_FEATURES_RATIO) {
    require_share(name, options.max_features);
  } else if (options.max_features_mode != CUML_ENSEMBLE_MAX_FEATURES_COUNT) {
    throw logic_error(
        std::format("{}: unknown mode {}", name, options.max_features_mode));
  }
}

}  // namespace

void require_options(const forest_options& options, forest_task task) {
  static_cast<void>(criterion_of(options.criterion, task));
  require_at_least("n-estimators", options.n_estimators, 1);
  require_limit("max-depth", options.max_depth, 1);
  require_limit("max-leaf-nodes", options.max_leaf_nodes, 2);
  require_max_features(options);
  require_at_least("n-bins", options.n_bins, 1);
  require_at_most("n-bins", options.n_bins, most_bins);
  require_at_least("min-samples-leaf", options.min_samples_leaf, 1);
  require_at_least("min-samples-split", options.min_samples_split, 2);
  require_finite_non_negative("min-impurity-decrease",
                              options.min_impurity_decrease);
  require_float("min-impurity-decrease", options.min_impurity_decrease);
  require_max_samples(options);
  if (options.oob_score && !options.bootstrap) {
    throw logic_error("oob-score: given without bootstrap");
  }
  require_at_least("n-streams", options.n_streams, 1);
  require_at_least("max-batch-size", options.max_batch_size, 1);
}

float max_features_ratio(int64_t m, int64_t d) {
  auto ratio =
      static_cast<float>(static_cast<double>(m) / static_cast<double>(d));
  while (sampled_columns(ratio, d) < m) {
    ratio = std::nextafter(ratio, std::numeric_limits<float>::infinity());
  }
  return ratio;
}

float columns_ratio(const forest_options& options, int64_t d) {
  if (options.max_features_mode == CUML_ENSEMBLE_MAX_FEATURES_RATIO) {
    return static_cast<float>(options.max_features);
  }
  const double m = options.max_features;
  if (m != std::floor(m) || m < 1 || m > static_cast<double>(d)) {
    throw logic_error(
        std::format("max-features: expected a whole number from 1 to the {} "
                    "columns of X, got {}",
                    d, printed(m)));
  }
  return max_features_ratio(static_cast<int64_t>(m), d);
}

int64_t sampled_columns(float ratio, int64_t d) {
  return std::max(int64_t{1},
                  static_cast<int64_t>(ratio * static_cast<float>(d)));
}

float rows_ratio(float ratio, int64_t n) {
  while (drawn_rows(ratio, n) > most_index) {
    ratio = std::nextafter(ratio, 0.0F);
  }
  return ratio;
}

int64_t drawn_rows(float ratio, int64_t n) {
  return static_cast<int64_t>(std::round(ratio * static_cast<float>(n)));
}

int32_t streams_on(int device, int32_t n_streams) {
  return device == 0 ? n_streams : 1;
}

ML::RF_params forest_params(const forest_options& options, forest_task task,
                            const tree_grid& grid, int device) {
  return ML::set_rf_params(
      options.max_depth == no_limit ? std::numeric_limits<int32_t>::max()
                                    : options.max_depth,
      options.max_leaf_nodes, grid.columns_ratio, static_cast<int>(grid.bins),
      options.min_samples_leaf, options.min_samples_split,
      static_cast<float>(options.min_impurity_decrease), options.bootstrap,
      options.n_estimators, grid.rows_ratio, options.seed,
      criterion_of(options.criterion, task),
      streams_on(device, options.n_streams), static_cast<int>(grid.batch));
}

}  // namespace cumlrkt::ensemble
