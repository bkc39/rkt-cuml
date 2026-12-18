#ifndef CUMLRKT_SVM_H
#define CUMLRKT_SVM_H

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

#define CUML_SVM_KERNEL_LINEAR 0
#define CUML_SVM_KERNEL_POLY 1
#define CUML_SVM_KERNEL_RBF 2
#define CUML_SVM_KERNEL_SIGMOID 3
#define CUML_SVM_KERNEL_PRECOMPUTED 4

#define CUML_SVM_GAMMA_NUMBER 0
#define CUML_SVM_GAMMA_SCALE 1
#define CUML_SVM_GAMMA_AUTO 2

#define CUML_SVM_APPLY_DECISION 0
#define CUML_SVM_APPLY_LABELS 1

CUMLRKT_API const char* cuml_svm_last_error(void);
CUMLRKT_API int cuml_svm_last_error_kind(void);
CUMLRKT_API int cuml_svm_check_abi(const rr_abi_tag* loaded);
CUMLRKT_API const char* cuml_svm_libcuml_version(void);

/* codes: int32 per row of x, each in [0, n_classes). Fits class `positive`
   (label 1) against class `negative` (label 0), or against every other class
   when negative is -1, on the rows of those classes in row order.
   sample_weight: NULL or one per row of x in x's dtype. class_weight: NULL or
   n_classes float64 multipliers, finite and > 0; row i's weight is
   fl_T(double(w_i) * class_weight[codes[i]]), w_i = 1 when sample_weight is
   NULL. Deposits in out: region 0 the n_s x d support vectors, row-major;
   region 1 their int32 row indices into x, ascending; region 2 the 1 x n_s
   dual coefficients y*alpha; region 3 the intercept. Row and element indices
   in messages are x's.
   empty_class: -1; the code of `negative` or `positive` when that class has
   no row of positive penalty; -2 when negative is -1 and no other row has
   one. Nothing is fitted or deposited then.
   n_classes 2, negative 0, positive 1, class_weight NULL is the binary call:
   no gather.
   With kernel CUML_SVM_KERNEL_PRECOMPUTED, x is the n x n kernel matrix,
   row-major, finite and symmetric, x[i][j] = k(x_i, x_j), and a pair fits
   x[rows][rows]; out gets three regions: int32 support ascending, 1 x n_s
   dual, intercept; gamma_mode, gamma, degree and coef0 are validated, not
   used; *gamma_used = 0. */
CUMLRKT_API int cuml_svm_svc_fit(
    void* handle, const rr_view* x, const rr_view* codes,
    const rr_view* sample_weight, const rr_view* class_weight, rr_deposit* out,
    int32_t n_classes, int32_t negative, int32_t positive, int32_t kernel,
    int32_t degree, int32_t gamma_mode, double gamma, double coef0, double C,
    double tol, double cache_size, int32_t max_iter, int32_t nochange_steps,
    double* gamma_used, int32_t* n_iter, int32_t* n_negative,
    int32_t* n_positive, int32_t* empty_class);
CUMLRKT_API void cuml_svm_svc_fit_job(void* args, size_t args_len,
                                      rr_job_outcome* outcome);

/* y: one per row of x, in x's dtype. Deposits in out as cuml_svm_svc_fit's
   regions 0-3: support vectors row-major, int32 support ascending, 1 x n_s
   dual (alpha - alpha*), intercept; kernel 4 as for cuml_svm_svc_fit. */
CUMLRKT_API int cuml_svm_svr_fit(void* handle, const rr_view* x,
                                 const rr_view* y, const rr_view* sample_weight,
                                 rr_deposit* out, int32_t kernel,
                                 int32_t degree, int32_t gamma_mode,
                                 double gamma, double coef0, double C,
                                 double tol, double epsilon, double cache_size,
                                 int32_t max_iter, int32_t nochange_steps,
                                 double* gamma_used, int32_t* n_iter,
                                 int32_t* n_support);
CUMLRKT_API void cuml_svm_svr_fit_job(void* args, size_t args_len,
                                      rr_job_outcome* outcome);

/* Deposits in out one value per row of x: the decision function in x's
   dtype (mode 0), or classes[decision >= 0] in classes' dtype (mode 1;
   int32 0/1 when classes is NULL). Kernels 0-3: support_vectors n_s x d,
   support NULL. Kernel 4: support_vectors NULL, support int32 n_s (each
   index below x's columns), x m x n. */
CUMLRKT_API int cuml_svm_apply(void* handle, const rr_view* x,
                               const rr_view* support_vectors,
                               const rr_view* support, const rr_view* dual_coef,
                               const rr_view* intercept, const rr_view* classes,
                               rr_deposit* out, int32_t kernel, int32_t degree,
                               double gamma, double coef0, double cache_size,
                               int32_t mode);
CUMLRKT_API void cuml_svm_apply_job(void* args, size_t args_len,
                                    rr_job_outcome* outcome);

CUMLRKT_API int cuml_svm_label_classes(void* handle, const rr_view* y,
                                       rr_deposit* out);
CUMLRKT_API void cuml_svm_label_classes_job(void* args, size_t args_len,
                                            rr_job_outcome* outcome);
CUMLRKT_API int cuml_svm_label_encode(void* handle, const rr_view* y,
                                      const rr_view* classes, rr_deposit* out);
CUMLRKT_API void cuml_svm_label_encode_job(void* args, size_t args_len,
                                           rr_job_outcome* outcome);

#ifdef __cplusplus
}
#endif

#endif
