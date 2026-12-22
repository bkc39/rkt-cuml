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

#define CUML_NEIGHBORS_ALGORITHM_BRUTE 0
#define CUML_NEIGHBORS_ALGORITHM_IVFFLAT 1
#define CUML_NEIGHBORS_ALGORITHM_IVFPQ 2
#define CUML_NEIGHBORS_ALGORITHM_RBC 3

#define CUML_NEIGHBORS_MODEL_KIND_IVFFLAT CUML_NEIGHBORS_ALGORITHM_IVFFLAT
#define CUML_NEIGHBORS_MODEL_KIND_IVFPQ CUML_NEIGHBORS_ALGORITHM_IVFPQ
#define CUML_NEIGHBORS_MODEL_KIND_RBC CUML_NEIGHBORS_ALGORITHM_RBC

CUMLRKT_API const char* cuml_neighbors_last_error(void);
CUMLRKT_API int cuml_neighbors_last_error_kind(void);
CUMLRKT_API int cuml_neighbors_check_abi(const rr_abi_tag* loaded);
CUMLRKT_API const char* cuml_neighbors_libcuml_version(void);

/* Checks x (float32 or float64, any strides) for search under metric (an
   ML::distance::DistanceType code, p its Minkowski exponent) and deposits in
   out region 0 its n x d float32 rounding, row-major. Under an algorithm
   other than BRUTE it then builds that index on the rounding and publishes
   it in model_out (region 0 its anchor), with *opaque_bytes a lower bound on
   its device bytes; under BRUTE model_out is left empty and *opaque_bytes 0.
   IVF takes nlist from 1 to n, nprobe at least 1, m from 0 (cuVS chooses)
   to d and n_bits from 4 to 8, with m (cuVS's choice when 0) times n_bits a
   multiple of 8, under metrics SQEUCLIDEAN, EUCLIDEAN, COSINE and
   INNER_PRODUCT. IVFFLAT under COSINE needs d at least 2. RBC takes
   EUCLIDEAN or HAVERSINE and d at most 3. */
CUMLRKT_API int cuml_neighbors_fit(void* handle, const rr_view* x,
                                   rr_deposit* out, rr_deposit* model_out,
                                   int32_t metric, double p, int32_t algorithm,
                                   int32_t nlist, int32_t nprobe, int32_t m,
                                   int32_t n_bits, int64_t* opaque_bytes);
CUMLRKT_API void cuml_neighbors_fit_job(void* args, size_t args_len,
                                        rr_job_outcome* outcome);

/* The k nearest rows of fitted (the fit's float32 copy) to each row of query,
   or with query NULL to each fitted row but itself, searched by algorithm:
   model is NULL under BRUTE, else the anchor of a live index of that kind
   built on fitted (the buffer the fit deposited in out region 0, not a copy)
   under metric and p; keep out's buffer alive while the model is searched.
   Under layout MATRICES,
   deposits in out region 0 the m x k float32 distances and region 1 the
   m x k int64 indices, both row-major, each row nearest first. Under
   CONNECTIVITY or DISTANCE, deposits the m x n graph in CSR
   (raftrkt::deposit_csr): int32 indptr i * k, int32 indices in neighbour
   order, and float32 data, the distances under DISTANCE and 1 under
   CONNECTIVITY, zeros kept. An IVF row the probed lists cannot fill is
   refused; RBC searches brute force when k (k + 1 without query) exceeds
   the lesser of the integer square root of n and 1024. */
CUMLRKT_API int cuml_neighbors_kneighbors(void* handle, const rr_view* fitted,
                                          const rr_view* model,
                                          const rr_view* query, rr_deposit* out,
                                          int32_t k, int32_t metric, double p,
                                          int32_t layout, int32_t algorithm);
CUMLRKT_API void cuml_neighbors_kneighbors_job(void* args, size_t args_len,
                                               rr_job_outcome* outcome);

/* The fitted rows (the fit's float32 copy) within radius of each row of query,
   or with query NULL of each fitted row but itself (a duplicate of it kept),
   under EUCLIDEAN on at most 3 columns. A pair is kept when s, the float32 sum
   in column order of the float32 squares of the float32 differences (round to
   nearest, no contraction), is at most the float32 square of radius rounded
   to float32. model is NULL under BRUTE, else the live index of algorithm
   built on fitted. An RBC model's index is searched; any other fit builds a
   temporary RBC index for the call. cuVS's search runs at radius plus an
   allowance for its expanded-L2 pruning, and its candidates are filtered by
   the rule above. Deposits the m x n graph in CSR: int32 indptr, int32
   indices ascending in each row, float32 data (sqrt(s) under DISTANCE, 1
   under CONNECTIVITY; zeros kept). */
CUMLRKT_API int cuml_neighbors_radius_graph(void* handle, const rr_view* fitted,
                                            const rr_view* model,
                                            const rr_view* query,
                                            rr_deposit* out, int32_t metric,
                                            double radius, int32_t layout,
                                            int32_t algorithm);
CUMLRKT_API void cuml_neighbors_radius_graph_job(void* args, size_t args_len,
                                                 rr_job_outcome* outcome);

/* Frees the index behind a model anchor; a second release returns. */
CUMLRKT_API int cuml_neighbors_model_release(void* handle,
                                             const rr_view* model);
CUMLRKT_API void cuml_neighbors_model_release_job(void* args, size_t args_len,
                                                  rr_job_outcome* outcome);

#ifdef __cplusplus
}
#endif

#endif
