#pragma once

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <raft/core/handle.hpp>
#include <random>
#include <rmm/device_uvector.hpp>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "ensemble_fixture.hpp"
#include "forest_fit_checks.hpp"
#include "forest_options.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::test {

// cuML's defaults, but for fewer trees.
inline ensemble::forest_options default_options() {
  return {.criterion = CUML_ENSEMBLE_CRITERION_GINI,
          .n_estimators = 4,
          .max_depth = -1,
          .max_leaf_nodes = -1,
          .max_features_mode = CUML_ENSEMBLE_MAX_FEATURES_RATIO,
          .max_features = 1,
          .n_bins = 128,
          .min_samples_leaf = 1,
          .min_samples_split = 2,
          .min_impurity_decrease = 0,
          .bootstrap = true,
          .max_samples = 1,
          .seed = 0,
          .n_streams = 2,
          .max_batch_size = 4096};
}

constexpr int64_t default_rows = 256;

template <typename T>
std::vector<T> every_row(T value) {
  return std::vector<T>(static_cast<std::size_t>(default_rows), value);
}

struct fit_shape {
  int64_t n = default_rows;
  int64_t d = 4;
  // Classes, or a regression's distinct targets, from 1.
  int32_t k = 3;
  bool learnable = true;
};

template <typename T>
rr_view device_view(rmm::device_uvector<T>& data, std::vector<int64_t> shape,
                    bool col_major = false) {
  rr_view v{};
  v.data = data.data();
  v.dtype = raftrkt::dtype_code<T>;
  v.memory = RR_MEMORY_DEVICE;
  v.rank = static_cast<int32_t>(shape.size());
  int64_t step = 1;
  for (std::size_t j = 0; j < shape.size(); ++j) {
    const std::size_t i = col_major ? j : shape.size() - 1 - j;
    v.shape[i] = shape[i];
    v.strides[i] = step;
    step *= shape[i];
  }
  return v;
}

// One fit's arguments, which a test may spoil, and what came back. A regression
// has targets of X's type for codes.
template <typename T, typename L = int32_t>
class fit_call {
 public:
  static constexpr bool regresses = std::is_floating_point_v<L>;
  fit_call(const resources& res, const fit_shape& s)
      : handle_(res.handle),
        raft_(*static_cast<const raft::handle_t*>(res.handle)),
        shape(s),
        n_classes(s.k),
        x_(0, raft_.get_stream()),
        codes_(0, raft_.get_stream()),
        weights_(0, raft_.get_stream()),
        class_weights_(0, raft_.get_stream()) {
    std::mt19937 random(1);
    constexpr T grid = 8;
    constexpr uint32_t values = 97;
    std::vector<T> drawn;
    std::vector<L> targets;
    const auto k = static_cast<uint32_t>(s.k);
    for (int64_t i = 0; i < s.n; ++i) {
      uint32_t first = 0;
      for (int64_t j = 0; j < s.d; ++j) {
        const auto value = static_cast<uint32_t>(random() % values);
        first = j == 0 ? value : first;
        drawn.push_back(static_cast<T>(value) / grid);
      }
      const auto c =
          static_cast<int32_t>(s.learnable ? first * k / values : random() % k);
      targets.push_back(static_cast<L>(i < s.k ? static_cast<int32_t>(i) : c) +
                        (regresses ? 1 : 0));
    }
    features_like(drawn);
    codes_like(targets);
    if (regresses) {
      options.criterion = CUML_ENSEMBLE_CRITERION_MSE;
    }
  }
  ~fit_call() {
    reset();
  }
  fit_call(const fit_call&) = delete;
  fit_call& operator=(const fit_call&) = delete;
  fit_call(fit_call&&) = delete;
  fit_call& operator=(fit_call&&) = delete;

  // Row-major values.
  void features_like(const std::vector<T>& values, bool col_major = false) {
    features = values;
    std::vector<T> sent = values;
    if (col_major) {
      for (int64_t i = 0; i < shape.n; ++i) {
        for (int64_t j = 0; j < shape.d; ++j) {
          sent[static_cast<std::size_t>((j * shape.n) + i)] =
              values[static_cast<std::size_t>((i * shape.d) + j)];
        }
      }
    }
    x_ = on_device(raft_, sent);
    x = device_view(x_, {shape.n, shape.d}, col_major);
  }
  void codes_like(const std::vector<L>& values) {
    labels = values;
    codes_ = on_device(raft_, values);
    codes = device_view(codes_, {static_cast<int64_t>(values.size())});
  }
  void weigh(const std::vector<T>& values) {
    weights_ = on_device(raft_, values);
    weights = device_view(weights_, {static_cast<int64_t>(values.size())});
  }
  void weigh_classes(const std::vector<double>& values) {
    class_weights_ = on_device(raft_, values);
    class_weights =
        device_view(class_weights_, {static_cast<int64_t>(values.size())});
  }

  [[nodiscard]] ensemble::fit_views views() const {
    return {&x, &codes, weights ? &*weights : nullptr,
            class_weights ? &*class_weights : nullptr};
  }
  [[nodiscard]] ensemble::training<T, L> checked() const {
    if constexpr (regresses) {
      return ensemble::checked_regression<T>(raft_, views(), options);
    } else {
      return ensemble::checked_classification<T>(raft_, views(), n_classes,
                                                 balanced, options);
    }
  }
  [[nodiscard]] const raft::handle_t& handle() const {
    return raft_;
  }

  std::string run() {
    reset();
    const int status = fit();
    kind = cuml_ensemble_last_error_kind();
    return outcome(status);
  }
  // The forest's bytes, or what refused the fit.
  std::string bytes() {
    const std::string fitted = run();
    if (fitted != "accepted") {
      return fitted;
    }
    const host_bytes into(0);
    EXPECT_EQ(outcome(cuml_ensemble_forest_dump(handle_, model.regions,
                                                into.ticket())),
              "accepted");
    return into.read();
  }
  [[nodiscard]] std::vector<T> importance_values() const {
    std::vector<T> host(static_cast<std::size_t>(shape.d));
    EXPECT_EQ(cudaMemcpy(host.data(), importances.regions[0].data,
                         host.size() * sizeof(T), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }

  // One for each row, or row and class.
  [[nodiscard]] std::vector<double> oob_answers() const {
    const rr_view& region = oob.regions[0];
    EXPECT_EQ(region.dtype, RR_DTYPE_FLOAT64);
    std::vector<double> host(static_cast<std::size_t>(
        region.shape[0] * (region.rank == 2 ? region.shape[1] : 1)));
    EXPECT_EQ(cudaMemcpy(host.data(), region.data, host.size() * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }

  void reset() {
    for (rr_deposit* r : {&model, &importances, &oob}) {
      if (r->state == RR_DEPOSIT_FILLED) {
        r->release(r->owner);
      }
      *r = {};
      r->handle = handle_;
      r->state = RR_DEPOSIT_OPEN;
    }
  }

 private:
  int fit() {
    const ensemble::forest_options& o = options;
    const ensemble::fit_views v = views();
    if constexpr (regresses) {
      return cuml_ensemble_random_forest_regressor_fit(
          handle_, v.x, v.targets, v.sample_weight, &model, &importances, &oob,
          o.oob_score ? 1 : 0, o.criterion, o.n_estimators, o.max_depth,
          o.max_leaf_nodes, o.max_features_mode, o.max_features, o.n_bins,
          o.min_samples_leaf, o.min_samples_split, o.min_impurity_decrease,
          o.bootstrap ? 1 : 0, o.max_samples, o.seed, o.n_streams,
          o.max_batch_size, &dtype, &task, &n_trees, &n_features, &n_outputs,
          &leaf_size, &opaque_bytes, &oob_value);
    } else {
      return cuml_ensemble_random_forest_classifier_fit(
          handle_, v.x, v.targets, v.sample_weight, v.class_weight, &model,
          &importances, &oob, o.oob_score ? 1 : 0, n_classes, balanced ? 1 : 0,
          o.criterion, o.n_estimators, o.max_depth, o.max_leaf_nodes,
          o.max_features_mode, o.max_features, o.n_bins, o.min_samples_leaf,
          o.min_samples_split, o.min_impurity_decrease, o.bootstrap ? 1 : 0,
          o.max_samples, o.seed, o.n_streams, o.max_batch_size, &dtype, &task,
          &n_trees, &n_features, &n_outputs, &leaf_size, &opaque_bytes,
          &empty_class, &oob_value);
    }
  }

  void* handle_;
  const raft::handle_t& raft_;

 public:
  fit_shape shape;
  std::vector<T> features;
  std::vector<L> labels;
  rr_view x{};
  rr_view codes{};
  std::optional<rr_view> weights;
  std::optional<rr_view> class_weights;
  int32_t n_classes;
  bool balanced = false;
  ensemble::forest_options options = default_options();

  rr_deposit model{};
  rr_deposit importances{};
  rr_deposit oob{};
  int kind = 0;
  int32_t dtype = -1;
  int32_t task = -1;
  int64_t n_trees = 0;
  int64_t n_features = 0;
  int64_t n_outputs = 0;
  int64_t leaf_size = 0;
  int64_t opaque_bytes = 0;
  int32_t empty_class = 0;
  double oob_value = 0;

 private:
  rmm::device_uvector<T> x_;
  rmm::device_uvector<L> codes_;
  rmm::device_uvector<T> weights_;
  rmm::device_uvector<double> class_weights_;
};

template <typename T>
using regression_call = fit_call<T, T>;

// 1/8 to 13/8, so that their sums are exact.
template <typename T>
std::vector<T> dyadic_weights(int64_t n) {
  constexpr int64_t distinct = 13;
  constexpr T eighths = 8;
  std::vector<T> w;
  for (int64_t i = 0; i < n; ++i) {
    w.push_back(static_cast<T>(1 + (i % distinct)) / eighths);
  }
  return w;
}

}  // namespace cumlrkt::test
