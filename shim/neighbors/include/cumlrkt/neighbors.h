#ifndef CUMLRKT_NEIGHBORS_H
#define CUMLRKT_NEIGHBORS_H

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

#define CUML_NEIGHBORS_METRIC_SQEUCLIDEAN 0
#define CUML_NEIGHBORS_METRIC_EUCLIDEAN 1
#define CUML_NEIGHBORS_METRIC_COSINE 2
#define CUML_NEIGHBORS_METRIC_MANHATTAN 3
#define CUML_NEIGHBORS_METRIC_INNER_PRODUCT 6
#define CUML_NEIGHBORS_METRIC_CHEBYSHEV 7
#define CUML_NEIGHBORS_METRIC_CANBERRA 8
#define CUML_NEIGHBORS_METRIC_MINKOWSKI 9
#define CUML_NEIGHBORS_METRIC_CORRELATION 10
#define CUML_NEIGHBORS_METRIC_HAVERSINE 13
#define CUML_NEIGHBORS_METRIC_JENSENSHANNON 15

#define CUML_NEIGHBORS_LAYOUT_MATRICES 0
#define CUML_NEIGHBORS_LAYOUT_CONNECTIVITY 1
#define CUML_NEIGHBORS_LAYOUT_DISTANCE 2

CUMLRKT_API const char* cuml_neighbors_last_error(void);
CUMLRKT_API int cuml_neighbors_last_error_kind(void);
CUMLRKT_API int cuml_neighbors_check_abi(const rr_abi_tag* loaded);
CUMLRKT_API const char* cuml_neighbors_libcuml_version(void);

/* Checks x (float32 or float64, any strides) for search under metric (an
   ML::distance::DistanceType code, p its Minkowski exponent) and deposits in
   out region 0 its n x d float32 rounding, row-major. */
CUMLRKT_API int cuml_neighbors_fit(void* handle, const rr_view* x,
                                   rr_deposit* out, int32_t metric, double p);
CUMLRKT_API void cuml_neighbors_fit_job(void* args, size_t args_len,
                                        rr_job_outcome* outcome);

/* The k nearest rows of fitted (the fit's float32 copy) to each row of query,
   or with query NULL to each fitted row but itself. Under layout MATRICES,
   deposits in out region 0 the m x k float32 distances and region 1 the
   m x k int64 indices, both row-major. Under CONNECTIVITY or DISTANCE,
   deposits the m x n graph in CSR (raftrkt::deposit_csr): int32 indptr
   i * k, int32 indices in neighbour order, and float32 data, the distances
   under DISTANCE and 1 under CONNECTIVITY, zeros kept. */
CUMLRKT_API int cuml_neighbors_kneighbors(void* handle, const rr_view* fitted,
                                          const rr_view* query, rr_deposit* out,
                                          int32_t k, int32_t metric, double p,
                                          int32_t layout);
CUMLRKT_API void cuml_neighbors_kneighbors_job(void* args, size_t args_len,
                                               rr_job_outcome* outcome);

#ifdef __cplusplus
}
#endif

#endif
