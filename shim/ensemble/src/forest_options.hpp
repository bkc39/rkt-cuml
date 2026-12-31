#pragma once

#include <cstdint>
#include <cuml/ensemble/randomforest.hpp>

namespace cumlrkt::ensemble {

struct forest_options {
  int32_t criterion;
  int32_t n_estimators;
  int32_t max_depth;
  int32_t max_leaf_nodes;
  int32_t max_features_mode;
  double max_features;
  int32_t n_bins;
  int32_t min_samples_leaf;
  int32_t min_samples_split;
  double min_impurity_decrease;
  bool bootstrap;
  double max_samples;
  uint64_t seed;
  int32_t n_streams;
  int32_t max_batch_size;
  bool oob_score = false;
};

inline constexpr int32_t no_limit = -1;

enum class forest_task : uint8_t { classification, regression };

void require_options(const forest_options& options, forest_task task);

// The float32 ratio that has cuML sample exactly m of d columns.
float max_features_ratio(int64_t m, int64_t d);

float columns_ratio(const forest_options& options, int64_t d);

// As cuML counts them (builder.cuh), from a float32 ratio.
int64_t sampled_columns(float ratio, int64_t d);

// max-samples as cuML gets it: lowered where the rows that it draws from n
// would round past the index type.
float rows_ratio(float ratio, int64_t n);

int64_t drawn_rows(float ratio, int64_t n);

// cuML's OpenMP region leaves its threads on device 0, so on another device it
// may run only on the thread that called it.
int32_t streams_on(int device, int32_t n_streams);

struct tree_grid {
  int64_t bins;
  int64_t batch;
  float columns_ratio;
  float rows_ratio;
};

// Its n_streams is what will run: at most the trees and the OpenMP threads.
// The options are checked.
ML::RF_params forest_params(const forest_options& options, forest_task task,
                            const tree_grid& grid, int device);

}  // namespace cumlrkt::ensemble
