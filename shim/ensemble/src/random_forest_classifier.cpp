#include <cstdint>
#include <raft/core/handle.hpp>
#include <utility>

#include "cumlrkt/common.hpp"
#include "cumlrkt/ensemble.h"
#include "cumlrkt/support.hpp"
#include "forest_fit.hpp"
#include "forest_fit_checks.hpp"
#include "forest_options.hpp"
#include "forest_publish.hpp"
#include "raftrkt/job.hpp"
#include "raftrkt/view.hpp"

namespace {

using namespace cumlrkt::ensemble;

}  // namespace

extern "C" {

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
int cuml_ensemble_random_forest_classifier_fit(
    void* handle, const rr_view* X, const rr_view* codes,
    const rr_view* sample_weight, const rr_view* class_weight,
    rr_deposit* model, rr_deposit* importances, rr_deposit* oob,
    int32_t oob_score, int32_t n_classes, int32_t balanced, int32_t criterion,
    int32_t n_estimators, int32_t max_depth, int32_t max_leaf_nodes,
    int32_t max_features_mode, double max_features, int32_t n_bins,
    int32_t min_samples_leaf, int32_t min_samples_split,
    double min_impurity_decrease, int32_t bootstrap, double max_samples,
    uint64_t seed, int32_t n_streams, int32_t max_batch_size, int32_t* dtype,
    int32_t* task, int64_t* n_trees, int64_t* n_features, int64_t* n_outputs,
    int64_t* leaf_size, int64_t* opaque_bytes, int32_t* empty,
    double* oob_value) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return cumlrkt::guarded(
      handle,
      {{"X", X},
       {"y", codes},
       {"sample-weight", sample_weight},
       {"class-weight", class_weight}},
      [&](const raft::handle_t& h) {
        const bool scored = oob_score != 0;
        const fit_results results =
            checked_results({model,
                             importances,
                             oob,
                             oob_value,
                             {dtype, task, n_trees, n_features, n_outputs,
                              leaf_size, opaque_bytes}},
                            scored);
        int32_t* const empty_out = raftrkt::require(empty, "empty_class");
        *empty_out = -1;
        const forest_options options{
            .criterion = criterion,
            .n_estimators = n_estimators,
            .max_depth = max_depth,
            .max_leaf_nodes = max_leaf_nodes,
            .max_features_mode = max_features_mode,
            .max_features = max_features,
            .n_bins = n_bins,
            .min_samples_leaf = min_samples_leaf,
            .min_samples_split = min_samples_split,
            .min_impurity_decrease = min_impurity_decrease,
            .bootstrap = bootstrap != 0,
            .max_samples = max_samples,
            .seed = seed,
            .n_streams = n_streams,
            .max_batch_size = max_batch_size,
            .oob_score = scored};
        const fit_views views{X, codes, sample_weight, class_weight};
        cumlrkt::on_floats(X, "X", [&](auto tag) {
          using T = decltype(tag);
          try {
            fit_alone(
                h,
                [&] {
                  return checked_classification<T>(h, views, n_classes,
                                                   balanced != 0, options);
                },
                [&](fitted<T>&& grown) {
                  publish_fitted<int32_t>(h, std::move(grown), views, results);
                });
          } catch (const empty_class& e) {
            *empty_out = e.code();
          }
        });
      });
}

CUMLRKT_JOB(cuml_ensemble_random_forest_classifier_fit)
}
