#ifndef CUMLRKT_ENSEMBLE_H
#define CUMLRKT_ENSEMBLE_H

#include <stddef.h>
#include <stdint.h>

#include "cumlrkt/api.h"
#include "raftrkt/abi.h"
#include "raftrkt/array.h"
#include "raftrkt/deposit.h"
#include "raftrkt/job.h"

#ifdef __cplusplus
extern "C" {
#endif

CUMLRKT_API const char* cuml_ensemble_last_error(void);
CUMLRKT_API int cuml_ensemble_last_error_kind(void);
CUMLRKT_API int cuml_ensemble_check_abi(const rr_abi_tag* loaded);
CUMLRKT_API const char* cuml_ensemble_libcuml_version(void);

#define CUML_ENSEMBLE_MODEL_KIND_FOREST 1

/* Host bytes that cross in pieces: short calls, at most 4 MiB copied by one.
   A job takes the same handle as a uint64. */
typedef struct cuml_ensemble_bytes cuml_ensemble_bytes;

CUMLRKT_API int cuml_ensemble_bytes_create(int64_t length,
                                           cuml_ensemble_bytes** out);
CUMLRKT_API int cuml_ensemble_bytes_write(cuml_ensemble_bytes* bytes,
                                          int64_t offset, const void* from,
                                          int64_t n);
CUMLRKT_API int cuml_ensemble_bytes_length(const cuml_ensemble_bytes* bytes,
                                           int64_t* out);
CUMLRKT_API int cuml_ensemble_bytes_read(const cuml_ensemble_bytes* bytes,
                                         int64_t offset, void* to, int64_t n);
CUMLRKT_API int cuml_ensemble_bytes_free(cuml_ensemble_bytes* bytes);

/* model regions: the anchor alone. dtype is an rr_dtype; task is Treelite's
   TaskType. */
CUMLRKT_API int cuml_ensemble_forest_load(
    void* handle, uint64_t bytes, rr_deposit* model, int32_t* dtype,
    int32_t* task, int64_t* n_trees, int64_t* n_features, int64_t* n_outputs,
    int64_t* leaf_size, int64_t* opaque_bytes);
CUMLRKT_API void cuml_ensemble_forest_load_job(void* args, size_t args_len,
                                               rr_job_outcome* outcome);

/* Replaces the bytes held by `into`. */
CUMLRKT_API int cuml_ensemble_forest_dump(void* handle, const rr_view* model,
                                          uint64_t into);
CUMLRKT_API void cuml_ensemble_forest_dump_job(void* args, size_t args_len,
                                               rr_job_outcome* outcome);

#define CUML_ENSEMBLE_OUTPUT_VALUE 0
#define CUML_ENSEMBLE_OUTPUT_PER_TREE 1
#define CUML_ENSEMBLE_OUTPUT_LEAF_ID 2

/* X is a row-major matrix of the forest's dtype. out regions: a row-major
   matrix, a row for each row of X; int32 for leaf ids and X's dtype for the
   rest. */
CUMLRKT_API int cuml_ensemble_forest_predict(void* handle, const rr_view* model,
                                             const rr_view* X, rr_deposit* out,
                                             int32_t output);
CUMLRKT_API void cuml_ensemble_forest_predict_job(void* args, size_t args_len,
                                                  rr_job_outcome* outcome);

#define CUML_ENSEMBLE_CRITERION_GINI 0
#define CUML_ENSEMBLE_CRITERION_ENTROPY 1
#define CUML_ENSEMBLE_CRITERION_MSE 2
#define CUML_ENSEMBLE_CRITERION_POISSON 3
#define CUML_ENSEMBLE_CRITERION_GAMMA 4
#define CUML_ENSEMBLE_CRITERION_INVERSE_GAUSSIAN 5

#define CUML_ENSEMBLE_MAX_FEATURES_COUNT 0
#define CUML_ENSEMBLE_MAX_FEATURES_RATIO 1

/* X: float32 or float64, either layout. codes: int32, 0 to n_classes - 1.
   sample_weight (X's dtype) and class_weight (float64) may be null; balanced
   excludes class_weight. max_depth and max_leaf_nodes: -1 for no limit.
   max_features: a count, or a ratio in (0, 1]. min_samples_*: rows.
   model regions: the anchor alone. importances regions: a vector of X's dtype
   and columns. oob_score, only with bootstrap: oob regions are then a row-major
   float64 matrix, for each row the mean of the trees that did not draw it, NaN
   where every tree did, and oob_value the accuracy over the others; without it
   neither is touched. dtype to opaque_bytes are forest_load's. empty_class: -1,
   or the first class that has no weight to balance; then nothing else is
   filled. */
CUMLRKT_API int cuml_ensemble_random_forest_classifier_fit(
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
    int64_t* leaf_size, int64_t* opaque_bytes, int32_t* empty_class,
    double* oob_value);
CUMLRKT_API void cuml_ensemble_random_forest_classifier_fit_job(
    void* args, size_t args_len, rr_job_outcome* outcome);

#define CUML_ENSEMBLE_CLASSIFY_LABELS 0
#define CUML_ENSEMBLE_CLASSIFY_PROBA 1
#define CUML_ENSEMBLE_CLASSIFY_LOG_PROBA 2

/* X: finite, else as forest_predict takes it. classes: a label for each of the
   model's outputs, or null for int32 codes; read for labels only. out regions:
   a vector of labels, or a row-major matrix of X's dtype. */
CUMLRKT_API int cuml_ensemble_forest_classify(void* handle,
                                              const rr_view* model,
                                              const rr_view* X,
                                              const rr_view* classes,
                                              int32_t mode, rr_deposit* out);
CUMLRKT_API void cuml_ensemble_forest_classify_job(void* args, size_t args_len,
                                                   rr_job_outcome* outcome);

/* y: a vector of X's dtype. oob regions: a float64 vector; oob_value: its R2.
   The rest as random_forest_classifier_fit has it. */
CUMLRKT_API int cuml_ensemble_random_forest_regressor_fit(
    void* handle, const rr_view* X, const rr_view* y,
    const rr_view* sample_weight, rr_deposit* model, rr_deposit* importances,
    rr_deposit* oob, int32_t oob_score, int32_t criterion, int32_t n_estimators,
    int32_t max_depth, int32_t max_leaf_nodes, int32_t max_features_mode,
    double max_features, int32_t n_bins, int32_t min_samples_leaf,
    int32_t min_samples_split, double min_impurity_decrease, int32_t bootstrap,
    double max_samples, uint64_t seed, int32_t n_streams,
    int32_t max_batch_size, int32_t* dtype, int32_t* task, int64_t* n_trees,
    int64_t* n_features, int64_t* n_outputs, int64_t* leaf_size,
    int64_t* opaque_bytes, double* oob_value);
CUMLRKT_API void cuml_ensemble_random_forest_regressor_fit_job(
    void* args, size_t args_len, rr_job_outcome* outcome);

/* X as forest_classify takes it; a model of one output. out regions: a vector
   of X's dtype. */
CUMLRKT_API int cuml_ensemble_forest_regress(void* handle, const rr_view* model,
                                             const rr_view* X, rr_deposit* out);
CUMLRKT_API void cuml_ensemble_forest_regress_job(void* args, size_t args_len,
                                                  rr_job_outcome* outcome);

CUMLRKT_API int cuml_ensemble_label_classes(void* handle, const rr_view* y,
                                            rr_deposit* out);
CUMLRKT_API void cuml_ensemble_label_classes_job(void* args, size_t args_len,
                                                 rr_job_outcome* outcome);
CUMLRKT_API int cuml_ensemble_label_encode(void* handle, const rr_view* y,
                                           const rr_view* classes,
                                           rr_deposit* out);
CUMLRKT_API void cuml_ensemble_label_encode_job(void* args, size_t args_len,
                                                rr_job_outcome* outcome);

CUMLRKT_API int cuml_ensemble_model_release(void* handle, const rr_view* model);
CUMLRKT_API void cuml_ensemble_model_release_job(void* args, size_t args_len,
                                                 rr_job_outcome* outcome);

#ifdef __cplusplus
}
#endif

#endif
