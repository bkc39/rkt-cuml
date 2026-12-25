# Upstream bugs

Found by the cluster arc (#5), the metrics leg (A2, #34), the PCA leg (A4, #47), the truncated SVD leg
(A5, #48), the UMAP leg (B1, #50), the linear-model legs (L1–L5) and the SVM legs (V0–V2) against libcuml 26.08.00, cuVS 26.08.01 and raft
26.08. None is filed upstream (owner, 2026-10-20: log locally). Each is refused,
worked around or documented by the shim, and a test pins it; the leg's PR
packet (§4) has the detail.

## cuML

| leg | behaviour | where | rkt-cuml |
|---|---|---|---|
| 2 #16 | k-means is not reproducible run to run on one input, batch size and `random_state`: on 4096-row blobs the k-means++ n-init 3 winner changes and float32 random init flips single rows (float atomics); 5 of 32 blob cases changed labels or n-iter over 5 calls, as much at a repeated batch 32768 as at 7, 100, 4095 or 4096 | `kmeans/` | documented (`current-batch-samples`); the batch test weighs a batch against default refits |
| 3 #21 | `max_mbytes_per_batch` too small gives batch size 0, then `ceildiv(n, 0)`: SIGFPE | `dbscan/dbscan.cuh`, `dbscan/runner.cuh:121` | refused |
| 3 #21 | `metric="precomputed"` on a non-square X reads out of bounds | `dbscan/` | refused |
| 3 #21 | the cosine branch divides column j by row j's norm: wrong, order- and scale-dependent labels; out of bounds when d > n | `dbscan/vertexdeg/algo.cuh:173-184` | own unit rows on the euclidean path |
| 3 #21 | eps and min_samples unchecked: eps −1 acts as 1, min_samples ≤ 0 as 1 | `dbscan/` | refused |
| 5 #29 | spectral at n = 2 or 3 segfaults on both paths (Python requires only n ≥ 2) | spectral | refused below 4 |
| 5 #29 | n_components outside (0, n), n_clusters > n (labels out of range), n_init ≤ 0 (every label 1), n_neighbors 1, ≥ n or negative (RMM overflow) unchecked | spectral | refused |
| 5 #29 | NaN, Inf and 1e20 rows give silently wrong labels | spectral | refused |
| 5 #29 | the COO graph is unchecked: out-of-range index runs silently (10⁸ is an illegal address), lengths not compared, duplicate self-loops shrink the Laplacian below nnz, nnz = 0 fails with "invalid device ordinal" | spectral | refused |
| 5 #29 | labels renumber between otherwise identical runs | spectral | documented |
| 7 #12 | `min_cluster_size` below 2 segfaults; it is an `int` | `hdbscan/` | refused outside [2, 2³¹−1] |
| 7 #12 | `max_cluster_size` is an `int`: 2³¹ would read as unlimited | `hdbscan/` | refused past 2³¹−1 |
| 7 #12 | `cluster_selection_epsilon` −1 or NaN acts as 0 | `hdbscan/` | refused |
| 7 #12 | `alpha` 0, −1, NaN, or 0 as a float, gives all noise; below about 1e−17 too | `hdbscan/` | refused; the small range documented |
| 7 #12 | a NaN, Inf, 1e20 or 1e18 fit row becomes noise, other outputs unchanged | `hdbscan/` | refused past a squared norm of 2¹²⁵ |
| 7 #12 | a NaN or Inf query row is an illegal address (context poisoned) in `approximate_predict` and `membership_vector`; a 1e18 row predicts noise | `hdbscan/` prediction | refused past a squared norm of 2¹²⁵, as fit rows |
| 7 #12 | prediction with fewer than 2·min_samples training rows is an illegal address | `approximate_predict.cuh` | refused |
| 7 #12 | an empty query fails inside cuVS or RAFT | `hdbscan/` prediction | refused |
| 7 #12 | a query with the wrong column count gives garbage | `hdbscan/` prediction | refused |
| 7 #12 | the predict kernel indexes `selected_clusters` by caller labels | `approximate_predict.cuh` | labels are a model region |
| 7 #12 | `int` counts over edges, knn sizes and m·k memberships | `hdbscan/detail/` | refused past 2³¹−1 |
| A2 #34 | ARI sizes its table by the label range, not the label count: labels {0, 10⁵} ask for 80 GB, {0, 2⁴⁰} int64 for 17.6 TB | `metrics/adjusted_rand_index` | labels remapped to dense codes |
| A2 #34 | ARI on labels {0, 46341} is an illegal address (context poisoned): the table index is 32-bit | `metrics/adjusted_rand_index` | refused past 46340 distinct labels |
| A2 #34 | raw silhouette with labels outside [0, n_labels) is silent garbage (scores above 1) | `metrics/silhouette_score` | labels remapped to dense codes |
| A4 #47 | whitened transform and inverse scale by the call's own row count: 1 row is all zeros, 10 rows ×0.095 | `raft/linalg/detail/pca.cuh` `pca_transform`, `pca_inverse_transform` | whiten never passed; the shim scales |
| A4 #47 | noise variance averages d − k eigenvalues, null ones included, when n < d | `pca.cuh` `trunc_comp_exp_vars` | fit min(n, d) components; mean of λ[k:m] |
| A4 #47 | float32 explained variances go negative; singular values clamp, variances don't | `pca.cuh` | clamped to 0 |
| A4 #47 | covariance overflow (float32 3e38, float64 1e160) is NaN everywhere; float32 1e19 is garbage | `pca.cuh` (covariance gemm) | refused past √(max/(4nd)) |
| A4 #47 | covariance underflow: below about 1e-19 (float32) or 1e-154 (float64) XᵀX is subnormal or 0, so λ and σ are 0, the components arbitrary, and Jacobi returns NaN components (float32 1e-20, float64 1e-160) | `pca.cuh` (covariance gemm), `eigJacobi` | X fitted at a power-of-two scale, results scaled back |
| A4 #47 | n_components above n_rows accepted: arbitrary null-space components | `pca.cuh` `pca_fit` | refused past min(n, d) |
| A4 #47 | the column mean is not reproducible run to run | `raft::stats::mean` | documented; tolerance laws |
| A4 #47 | Jacobi: 0 sweeps means cusolver's default, 2³¹ wraps to int, non-convergence is silent; `syevd`'s dev_info is unread | `raft/linalg/detail/eig.cuh` | 0 and above 2³¹−1 refused; non-convergence documented |
| A4 #47 | `pcaFit` and `pcaTransform` write to their input | `pca.cuh` | the shim works on a copy |
| B1 #50 | UMAP fit uses a = b = −1 unless the caller fits them; find_ab is a different float32 gradient-descent fit, up to 1e-3 off umap-learn's | `umap/runner.cuh` `_fit`, `optimize.cuh` `find_params_ab` | Racket fits a, b (LM, normalised coordinates) |
| B1 #50 | Python's curve_fit for a, b is garbage at extreme spread: (1, 1) at 1e-6, b = −70.5 at 1e-3 | `umap.pyx` `find_ab_params` | fit in normalised coordinates; departure pinned |
| B1 #50 | nn_descent with an L1 or Linf metric raises "nn_descent does not support transform" during a fit | `knn_graph/algo.cuh:72-77` | refused by metric |
| B1 #50 | init_transform accumulates into the output (caller must zero) and indexes row·k in int | `runner.cuh:58-79` | output zeroed; refused past 2³¹−1 |
| B1 #50 | transform with n_epochs 1 or 2 runs 0 epochs: every edge trimmed, then "min_element failed to launch cub::DeviceReduce::ArgMin: cudaErrorInvalidValue" (P5) | `runner.cuh:549-559` | refused below 3 (B1-g) |
| B1 #50 | spectral init failure (incl. n ≤ n_components, and 12 identical rows with labels i mod 3, 1 component, random_state 1; k = 600 on 800 rows is now refused by f26) silently falls back to random init | `init_embed/runner.cuh` | n ≤ n-components refused; other failures documented (B1 r2 finding 1) |
| B1 #50 | n_neighbors 1 gives an empty graph (self weight 0), then "__copy:: D->H: failed: cudaErrorInvalidValue" (P6) | `fuzzy_simpl_set/naive.cuh`, `runner.cuh` `trim_graph` | refused below 2 |
| B1 #50 | smooth_knn_dist keeps max_nonzero in an int, truncating ρ when local_connectivity exceeds the non-zero count | `fuzzy_simpl_set/naive.cuh:51-75` | unreachable: local-connectivity fixed at 1 |
| B1 #50 | Python passes integer labels as float32: labels above 2²⁴ merge (P12) | `umap.pyx` `check_y` | dense codes |
| B1 #50 | nn-descent is not reproducible run to run, and gives non-finite embeddings at 10, 30 and 60 rows (P3, P7) | `knn_graph/algo.cuh`, cuvs#184 | documented; refused below 150 rows |
| B1 #50 | negative_sample_rate 0 is accepted and gives a finite, deterministic embedding (P4) | `optimize_batch_kernel` | accepted; lower bound 0 |
| B1 #50 | a fit on rows of magnitude 1e20 raises "ValueError: negative axis 0 index: -1"; NaN rows are refused only by Python's check (P8) | `umap.pyx`, `runner.cuh` | non-finite and over-large rows refused before the fit |
| B1 #50 | cosine with a zero row: the fit is finite after a spectral fallback warning, the transform gives NaN in that row (P9) | `knn_graph` cosine | zero-norm rows refused for cosine |
| B1 #50 | the optimisation diverges silently: learning-rate 1e35 gives an all-NaN (or inf) embedding (P10) | `optimize_batch_kernel` | non-finite scan after fit and transform |
| B1 #50 | transform picks its index width from the new rows alone, and init_transform reads `embeddings[indices[i+j] * n_components + d]` as an int product, so a training set with n·n-components past 2³¹−1 is read out of bounds | `umap.cu:138` `dispatch_to_uint64_t`, `runner.cuh:72` | refused past 2³¹−1 at transform (t10) |
| B1 #50 | learning-rate 1e-50 rounds `initial_alpha` to 0 in float32, and the fit silently returns the initial layout (B1 r0 p1) | `runner.cuh`, `optimize_batch_kernel` | refused below 2⁻¹²⁶ in float32 (f9) |
| B2 #51 | FFT t-SNE stops on mean \|x-step\|/2 (y ignored), checked from iteration 0: at learning rate 200, n ≥ 12000 stops at iteration 16–19, collapsed embedding (std 3e-6), kl 0 | `fft_tsne.cuh:729-760` | min_grad_norm 0 for fft (B2-b); L8 pins Python's collapse |
| B2 #51 | KL divergence computed only on the last iteration: 0 after an early stop; n_iter is one short after an early stop | `exact_tsne.cuh`, `fft_tsne.cuh` | kl #f, n-iter corrected |
| B2 #51 | Barnes-Hut spins forever once coordinates are non-finite (learning rate 1e30, early exaggeration 1e30, 1e19 rows, constant X, cosine zero row) | `barnes_hut_kernels.cuh` | not exposed (B2-a) |
| B2 #51 | NaN embedding without error (constant X, 1e19/1e20 rows, cosine zero row, n_neighbors 1, divergence, n ≤ 12), KL finite beside it | `distances.cuh` `normalize_distances`, integration | refused before (f5, f19–f22) and after (f23) |
| B2 #51 | init='pca' writes to X (≤ 9.5e-7) and builds the kNN from the written X | `tsne_runner.cuh:115` | shim works on a copy |
| B2 #51 | exact grid y = ⌈n/32⌉ exceeds 65535 past 2,097,120 rows: n = 2,097,121 raises cudaErrorInvalidValue at `exact_kernels.cuh:384` after 127 s of kNN (P5; n = 2,097,120 did not finish its kNN in 900 s) | `exact_kernels.cuh:369` | refused (f18) |
| B2 #51 | random_vector takes int size: n·2 narrows past 2³¹−1 (source) | `utils.cuh:53` | refused (f16) |
| B2 #51 | perplexity above n_neighbors is unreachable and acts as n_neighbors | `sigmas_kernel` | refused (f17) |
| B2 #51 | FFT at perplexity 5 with 90 neighbours: trustworthiness 0.507 against exact 0.967 | `fft_tsne` | n-neighbors defaults to 3·perplexity |
| B2 #51 | exact and Barnes-Hut are not reproducible for a fixed seed | atomics | Q-D oracles |
| B2 #51 | perplexity_max_iter 0 leaves P uninitialised; cufftDestroy skipped on a throw (source) | `exact_kernels.cuh:42`, `fft_tsne.cuh` | unreachable / documented |
| B2 #51 | a seeded FFT run is 1.3–1.9× slower than random_state=None (blobs 1000×10 0.35 s against 0.18 s, digits 0.355 against 0.21, 12000×50 0.705 against 0.56; P4) | `fft_tsne.cuh` deterministic path | seeds always drawn (B2-l) |
| B2 #51 | `square_distances` squares the kNN distances before normalising them, so under `L2Expanded` (sqeuclidean) it takes a fourth power, which overflows float32 to NaN once opposite rows reach a float32 squared norm of 2⁶²: 2⁶² and 2⁶²−2³⁵·⁸ give NaN, and so do two-column rows of exact squared norm 2⁶²−2³⁸−2³⁴·³ whose float32 norm rounds up to 2⁶² | `tsne_runner.cuh:210-217` | refused past 2⁶¹ under sqeuclidean (f20b) |
| B2 #51 | PCA init divides Y by its float32 standard deviation; once n·var passes float32's maximum the sum of y² is inf, exact returns an all-zero embedding without error and FFT gives NaN (16 rows at 4·10³⁸, 4000 at about 4·10³⁸; random init fits the same rows) | `tsne_runner.cuh:141-145` | refused past a total squared distance from the mean of 2¹²⁶ under pca init (f20d); constant embedding refused after the fit |
| B2 #51 | `square_distances` squares the L1 distance under manhattan, which overflows float32 for rows inside the 2¹²⁵ squared-norm bound: ±(3.5·10¹⁸)×3 gives NaN under FFT and exact | `tsne_runner.cuh:210-217` | refused past an L1 norm of 2^62.5 under manhattan (f20c) |
| B2 #51 | the squared kNN distances are scaled by 1/max, inf in float32 once the largest neighbour distance under the metric is below 2⁻⁶⁴, which gives NaN | `distances.cuh:147` | f23 after the fit; documented |
| B2 #51 | the same scaling is 0·inf = NaN when every computed kNN distance is 0: rows far from the origin, whose ‖x‖²+‖y‖²−2x·y cancels in float32 (a 1.7·10⁹ time column under euclidean), or duplicates filling every neighbourhood (40×(0,0), 40×(1,1), perplexity 5) | `distances.cuh:147` | f23 after the fit, advising "centre or rescale X, or raise n-neighbors"; documented |
| L0 #86 | `r2_score_py` on a constant y-true gives NaN, −inf or a huge finite negative (−6.0e13 for [0.1]×3 float32), depending on how the mean rounds | `raft/stats/detail/scores.cuh` `r2_score` | not called; constancy decided exactly |
| L0 #86 | `r2_score_py` and `accuracy_score_py` on n = 0 throw cudaErrorInvalidValue | `metrics/r2_score.cu`, `metrics/accuracy_score.cu` | not called; refused |
| L0 #86 | `accuracy_score_py` returns a float: 1/3 → 0.33333334, and counts round above 2²⁴ | `metrics/accuracy_score.cu` | not called; exact count |
| L0 #86 | float32 `r2_score_py` sums in float32 | `raft/stats/detail/scores.cuh` | not called; double sums |
| L0 #86 | Python cuML `mean_squared_error(squared=False)` on 2-D input takes the square root of the uniform average (0.8416 where sklearn's per-column RMSE gives 0.8227), and with `raw_values` returns the MSE | `python/cuml/cuml/metrics/regression.py` | `squared` not bound |
| L1 #87 | olsFit overwrites X under svd, qr and svd-qr, and y under qr; eig and the weight sqrt/square restore only to ulps; zero weights leave NaN in y | `cpp/src/glm/ols.cuh` | copy before mutate |
| L1 #87 | a constant column (or zero column, without an intercept) gives NaN under qr and an arbitrary coefficient under svd | `ols.cuh` | dropped; coefficient 0 |
| L1 #87 | eig returns results that are not least-squares solutions on collinear float32 data, without any error | `lstsqEig` | residual-cosine refusal |
| L1 #87 | olsFit asserts on n < 2, d < 1 and unknown algorithm ids; the header documents only algorithms 0–2 | `ols.cuh`, `glm.hpp` | refused before the call |
| L2 #88 | `ridgeSolve` zeroes singular values ≤ 1e-10 and drops every direction with s² + α < 1e-10, whatever the data's scale | `cpp/src/glm/ridge.cuh` (`zero_small_values`, `binary_div_skip_zero`) | one shared power-of-two staging with max(σ′², α′) ≈ 2^(2H) (L2-a) |
| L2 #88 | algo 0 (svdQR, `cusolverDngesvd`) throws `CUSOLVER_STATUS_INVALID_VALUE` when n_rows < n_cols | `ridge.cuh` `ridgeSVD` → raft `svdQR` | routed to eig |
| L2 #88 | `ridgeFit` accepts a negative α (an indefinite solve) without a check | `ridge.cuh` | refused (V8) |
| L3r #111 | float32 `ridgeEig` on a Gram singular to the dtype (eigenvalues below u·λ_max, u·κ₀ ≥ 1) is 4.1e-4 to 2.6e-3 off the exact solve relative to max\|c*\|, whatever α is: breast-cancer raw X (19 of 29 eigenvalues under u·λ_max, u·κ₀ = 3.8e4) at κ_α 10 to 2439, and 4.5e-5 (750·u) at κ_α = 1, where `ridgeSVD` is 1.1e-7; Python cuML 26.08 `Ridge(solver='eig')` matches to three digits (L2-k) | `cpp/src/glm/ridge.cuh` `ridgeEig` | handled here by: disclosure (L3r-a) |
| L3 #89 | a column with Σw̃x² + l2 ≤ 1e-5 gets coefficient 0, whatever the scale | `cd.cuh:68` | staging (L3-a) |
| L3 #89 | `coefMax < tol` stops CD after one epoch whenever every coefficient is under tol in the caller's units (rel to 2.08) | `cd.cuh:271` | refused (V16, V16b, L3-b) |
| L3 #89 | `initShuffle` reseeds the `mt19937(rand())` with 0: `'random` is one fixed order, `srand` has no effect, and one `rand()` is consumed per fit. The same in SGD. | `cd.cuh:198-199`, `shuffle.h:18`, `sgd.cuh:143-144` | no `#:random-state` (L3-f) |
| L3 #89 | Σw by `raft::stats::sum` is not deterministic, so weighted fits differ between runs from about 3000 rows, with or without intercept | `cd.cuh:158` | shim-side weighting (L3-g) |
| L3 #89 | α < 0 and l1_ratio ∉ [0,1] are accepted silently | `cd.cuh` | refused (V8, V8b) |
| L3 #89 | the residual starts from y, so a non-zero coef on entry is solved wrongly (no warm start) | `cd.cuh:210` | coef zeroed |
| L3 #89 | `int n_rows`/`n_cols`; the weighted `binary_mult` uses an `int` index (not probed) | `cd.cuh:127,184` | V12; weights never passed |
| L4 #90 | the binary weighted loss is divided by Σw but its gradient by N, so f and g disagree unless Σw = N: weights ×8 put the coefficients 0.13–0.45 off (l2) | `glm/qn/glm_base.cuh` 141–174 | weights rescaled to Σw̃ = m, penalties by m/(C·W) (L4-b) |
| L4 #90 | the softmax loss never reads the sample weights: weighted k = 3 fits equal the unweighted one bit for bit, 3–6e-2 off the weighted optimum | `glm/qn/glm_softmax.cuh` 175–181 | a weighted softmax adapted from it in the shim, under qn's own solver (#124; L4-c's refusal lifted) |
| L4 #90 | `lbfgs_memory` 0 segfaults (exit 139); −1 throws "cannot create std::vector larger than max_size()" | `glm/qn/qn_solvers.cuh` | refused below 1 (#11) |
| L4 #90 | the stop is not scale-invariant: X·2^±10 puts the fit 0.2 / 6e-3 off, X·2^±20 returns garbage after 2 iterations, silently | `glm/qn/qn_util.cuh` `check_convergence`, the absolute line-search cuts | one shared power-of-two staging from the median column spread (L4-a) and the post-solve check (L4-f) |
| L4 #90 | a line-search failure is a silent stop at the last good point (`OPT_LS_FAILED` only logged) | `glm/qn/qn_solvers.cuh` `qn_fit_x` | the post-solve check (L4-f) |
| L4 #90 | OWL-QN tests convergence on the gradient of the smooth part, so l1 fits stop almost only on the change or line-search tests | `glm/qn/qn_solvers.cuh` | documented; the check measures the pseudo-gradient |
| L4 #90 | `atomicAdd` reductions make fits non-repeatable above about 1000 rows (float32 rel 5e-4 at 2000 rows), and float32 softmax fits under l1 or elasticnet already at 150–200 rows (32 runs: 4–30 distinct fits, in Python too) | `glm/qn/glm_base.cuh` `mapThenSumReduce`, the softmax kernel | documented (L4-h); bitwise twins at n ≤ 200 except float32 multiclass OWL-QN, compared within 1e-3 |
| L4 #90 | `log_sigmoid` uses log(1 + exp) rather than log1p | `glm/qn/glm_logistic.cuh` | documented |
| L4 #90 | `predict_proba` returns float64 for two classes whatever X's dtype | the Python binary `predict_proba` path | probabilities in X's dtype for every k (L4-i) |

## cuVS

| leg | behaviour | where | rkt-cuml |
|---|---|---|---|
| 4 #26 | l1, manhattan, cityblock and cosine fail under `pairwise` with "kmeans requires L2Expanded" after allocating the n² graph; under `knn` components join by L2 whatever the metric | `kmeans_common.cuh:343`, `cross_component_nn.cuh:336` | euclidean only |
| 4 #26 | `pairwise` computes nnz = m·m in an `int`: at n = 46341 it asks for 18 EB | `connectivities.cuh:120,183` | refused past 46340 |
| 4 #26 | d = 0 is an illegal address that poisons the CUDA context | single linkage | refused |
| 4 #26 | n_clusters = 0 wraps a size inside RMM | single linkage | refused |
| 4 #26 | NaN, Inf and overflowing rows fail as "KNN graph could not be connected" or "Number of edges found by MST is invalid" | single linkage | refused |
| 4 #26 | `build_k` sums ⌊log₂ n⌋ + c in `size_t`, so a negative c wraps to k = n | `knn_graph.cuh:24` | c clamped |
| 4 #26 | at small k the knn path is not the MST (k = 2: 20–37% off scipy), and it is nondeterministic on ties | single linkage | documented |
| 4 #26 | the knn join is capped at 10 iterations: 1024 separated groups fail at the default c | single linkage | documented |
| 5 #29 | k-means++ allocates its (2+⌈ln k⌉)·n buffer with int extents | `kmeans.cuh:105,121` | refused past 2³¹−1 |
| A2 #34 | a silhouette chunk size of 0 or −1 hangs forever in a host loop | `stats/detail/batched/silhouette_score.cuh` | refused below 1 |
| A2 #34 | silhouette with a NaN, Inf or 1e20 (float32) row gives NaN for every sample | batched silhouette | refused past a squared norm of 2¹²⁵ (float64: 2¹⁰²¹) |
| A2 #34 | silhouette under cosine with an all-zero row gives NaN for every sample; a row whose squared norm is subnormal, or whose terms are (1000 columns at 1.3e-38), gives NaN, −inf or silently wrong samples | batched silhouette | refused below a squared norm of d·2⁻¹²⁶ (float64: d·2⁻¹⁰²²) for d columns |
| A2 #34 | pairwise distances underflow at tiny scale: float32 `sqeuclidean` silhouette samples of data scaled by 1e-19 are off by 0.98, float64 by 1e-14 at 1e-155; float32 `euclidean` sums squared differences before the root, so it fails once those near the least normal float: off by 0.86 at 1e-30; trustworthiness of X scaled by 1e-23 scores 0.401 for 0.511 | pairwise distances | documented; tests pin the float32 `sqeuclidean` and `euclidean` cases |
| A2 #34 | cosine distances are not clamped to [0, 2] (sklearn's `cosine_distances` clamps), so silhouette samples of rows pointing the same way exceed 1 by rounding: 1.0000004 (float32), 1 + 7e-16 (float64) | `CosineExpanded` distance | documented |
| A2 #34 | the batched silhouette counts n·n_labels and chunk² in an `int` | batched silhouette | refused past 2³¹−1 and chunk 46340 |
| B1 #50 | spectral embedding with n < 2·nev + 2 (UMAP's spectral init asks for nev = n_components + 1) sizes its Lanczos basis at ncv = min(n − nev, max(2·nev + 1, 20)) < nev + 2, and `lanczos_smallest` writes row nev + 1 of it (`lanczos.cuh:678-679`): at n = 2·nev a plain segfault, and under compute-sanitizer either 86 to 144 errors (6/2, 8/3, 40/19, 98/48, 798/398) or a host segfault whose summary still reads "0 errors" (exit 11; 400/199, 800/399); at n = 2·nev + 1 a host segfault (exit 139 plain, 11 under memcheck with "0 errors"), measured at 7/2, 9/3, 41/19, 99/48, 401/199 and 799/398; clean from n = 2·nev + 2 (B1 r0, corrected in B1 r1). Python: `UMAP(n_components=3, init="spectral", random_state=0).fit(X)` on 9 rows of 10-column blobs segfaults; 10 rows is clean | `spectral_embedding::transform`, raft `sparse/solver/detail/lanczos.cuh` | refused unless n ≥ 2(n-components + 2) (f26) |
| B1 #50 | spectral init divides the eigenvectors by their largest absolute value with no NaN check, so a degenerate solve returns NaN without throwing and the random fallback never runs: 6 rows, 1 component, labels i mod 3, `n_epochs=20` give an all-NaN embedding in Python cuML 26.08, at `learning_rate=0.01` too | `init_embed/spectral_algo.cuh:73-91` | refused by the non-finite scan (f25), whose advice names init `'random` (f29) |
| B3 #27 | spectral embedding at n ∈ {nev+1, nev+2} raises cudaErrorInvalidValue and reads out of bounds (164 memcheck errors, 4 rows/2 components with drop_first), process usable; n ∈ {2nev, 2nev+1} segfaults as in B1 | `spectral_embedding.cuh` compute_eigenpairs, `lanczos.cuh` | refused unless n ≥ 2(nev+1) (s7, g2) |
| B3 #27 | brute-force kNN past 256 neighbours breaks k-th-distance ties differently run to run, so the dense embedding is not repeatable (n ≥ 2570 at Python's n/10 default) | all_neighbors / select_k | default capped at 256; documented (B3-d) |
| B3 #27 | n_neighbors 1, n_neighbors = n, all-equal or doubly-duplicated rows, rows far from the origin (1e9), rows below 1e-24, all-zero weights: all-zero embedding, no error | lanczos breakdown, knn ties | s2, s12, s14, g7; tiny X rescaled (B3-h) |
| B3 #27 | X scaled 1e-22/1e-23 or offset 1e5: finite wrong embedding (float32 expanded L2 underflow/cancellation) | brute-force L2SqrtExpanded | tiny X rescaled; offset documented |
| B3 #27 | rows near 3e38 squared norm: cuBLAS dot failure, then illegal address (context poisoned); at 2^127 wrong and not repeatable | knn → laplacian → lanczos | refused past 2^125 (s11) |
| B3 #27 | n_neighbors > n: cuSPARSE nnz > size or cudaErrorInvalidValue; 0 and negative fail inside cuVS/RMM | create_connectivity_graph | refused (s2, s9) |
| B3 #27 | precomputed graphs are not symmetrised on the coordinate-list path (sklearn symmetrises): a graph that is not symmetric can give inaccurate eigenvectors or NaN | transform(coo) | used as given, documented; a refused fit says the graph is not symmetric (B3-l) |
| B3 #27 | duplicate self-loops make compute_graph_laplacian under-allocate its diagonal entries | raft `laplacian.cuh` | self-loops refused (g5) |
| B3 #27 | the coordinate-list transform solves duplicate entries unsummed (Python cuML sums them first): a split graph departs from its sum by up to 3.5·10⁻⁶; Python's sum is float32 in no fixed order: 1000 entries split (1, 2⁻²⁴, 2⁻²⁴) gave 1 for 989 to 992 of them over three runs | transform(coo) | summed in double, rounded once, in the shim (B3-z) |
| B3 #27 | eigen tolerance fixed at 1e-5: eigenvectors of close eigenvalues are approximate | lanczos | documented; L6 on gapped graphs |
| B3 #27 | the 1e-5 tolerance is an absolute residual, so without norm-laplacian weights spanning orders of magnitude give a wrong embedding, an all-zero column or "couldn't converge" | `lanczos.cuh` | weights rescaled to [1, 2) without norm-laplacian (B3-x); documented, the refusal advising norm-laplacian (B3-u); the twin pins a departure |
| B3 #27 | a graph of identical pieces (unit rings of 30, identical 30-gons at 3 neighbours) gives all-zero columns, or wrong eigenvectors without norm-laplacian | lanczos on repeated eigenvalues | graph path refused (B3-y); dense path documented, L11 pins it (B3-m) |
| B3 #27 | repeated Laplacian eigenvalues (rings, tori, complete graphs, stars) give wrong eigenvectors, a constant or zero column, NaN or "couldn't converge", with either Laplacian; some wrong eigenvectors have a residual no check sees | lanczos on repeated eigenvalues | graph path refused past 10⁻³ or constant (B3-y); dense path documented |
| B3 #27 | with norm-laplacian, a sample of degree 0 is an eigenvector of eigenvalue 1, so many such samples displace the graph's eigenvectors, out of order or missing; such a fit can be returned without an error | `laplacian_normalized`, lanczos | B3-y mirrors the unit diagonal; documented; a refusal names samples without edges (B3-v); L11 pins path 12 with 4 and with 30 |

## raft

| leg | behaviour | where | rkt-cuml |
|---|---|---|---|
| 3 #21 | `make_monotonic` uses `int tid`: labels at index ≥ 2³¹ are never remapped | `label/classlabels.cuh:122` | refused past 2³¹−1 rows |
| 5 #29, B1 #50 | Lanczos indexes its n·ncv basis in an `int`: past 2³¹ it corrupts memory and poisons the context. UMAP's spectral init reaches it through `lanczos_smallest` with nev = n-components + 1 (15,000,000 rows at 100 components is 3.0e9 entries; from source, not run) | `sparse/solver/lanczos.cuh:111` | refused by the shared `require_basis`, in spectral clustering and in UMAP's spectral init (f27) |
| 5 #29 | Lanczos never reports non-convergence; a NaN or huge tol gives garbage | `sparse/solver/lanczos.cuh` | tol refused, drift documented |
| 5 #29 | repeated eigenvalues break the single-vector Lanczos: disconnected cliques fail to converge, weakly linked cliques give a wrong partition silently | `sparse/solver/lanczos.cuh` | documented |
| 5 #29 | the spectral degrees sum in float32, so large weights overflow into a wrong partition | spectral Laplacian | refused past FLT_MAX |
| 5 #29 | Lanczos leaks a cuSPARSE handle under LSan | `sparse/solver/lanczos.cuh` | suppressed (`leak:libcusparse.so`) |
| L1 #87 | `lstsqSvdJacobi` creates a `gesvdjInfo` and never destroys it: 2 KiB of host memory per svd or svd-jacobi fit (and per d' = 1 fit, which olsFit sends to svd-jacobi) | `linalg/detail/lstsq.cuh:181` | suppressed (`leak:cusolverDnCreateGesvdjInfo`) |
| A2 #34 | `contingencyMatrix` sizes its square table from the first vector's min and max only: a predicted label outside that range writes out of bounds | `stats/detail/contingencyMatrix.cuh` | dense codes of both vectors, one K×K table |
| A2 #34 | trustworthiness with a NaN, Inf or 1e20 entry in X or X-embedded is an illegal address (context poisoned) | `stats/detail/trustworthiness_score.cuh` | refused past a squared norm of 2¹²⁵ |
| A2 #34 | trustworthiness at n-neighbors ≥ n is an illegal address; 2k ≥ n is outside the formula's domain | `stats/detail/trustworthiness_score.cuh` | refused at 2k ≥ n |
| A2 #34 | trustworthiness's batch loop never ends at a batch size of 0, and n·(k+1), batch·n and n·k are `int` | `stats/detail/trustworthiness_score.cuh` | refused below 1 and past 2³¹−1 |
| A5 #48 | rank-deficient X gives NaN singular values: √ of negative rounding eigenvalues | `linalg/detail/tsvd.cuh:382` `weighted_sqrt` | NaN mapped to +0 |
| A5 #48 | XᵀX overflow is a silent NaN in every output | `linalg/detail/tsvd.cuh:349` (Gram gemm) | refused past a squared Frobenius norm of 2¹²⁵ (float32) / 2¹⁰²¹ (float64) |
| A5 #48 | the ratio divides by the total variance unchecked: 0/0 is NaN | `linalg/detail/tsvd.cuh:522` | +0 when it is 0; near-constant noise documented |
| A5 #48 | n_components in (min(n, d), d] is accepted: the tail is an arbitrary null-space basis with NaN σ | `linalg/detail/tsvd.cuh:342` | refused past min(n, d) |
| A5 #48 | Gram underflow: below about 1e-19 (float32) or 1e-154 (float64) XᵀX is subnormal or 0, so σ, ev and ratio are 0 and the components arbitrary; at float32 1e-20 the subnormal total variance's reciprocal overflows and the ratio is 0 | `linalg/detail/tsvd.cuh` (Gram gemm, ratio) | X fitted at a power-of-two scale, results scaled back, as A4 #47; fit-transform's matrix is the transform of the unscaled X |
| A5 #48 | `tsvdTransform` and `tsvdInverseTransform` overflow to ±inf on finite X | `linalg/detail/tsvd.cuh` (gemm) | refused past max/(4·d) and max/(4·k) |
| L1 #87 | `DivideByNonZero` uses an absolute eps of 1e-10 and returns the numerator below it, so small singular directions are lost whatever the data's scale | `raft/linalg/lstsq.cuh` | per-column power-of-two prescale |
| L1 #87 | `weightedMean` is not deterministic from run to run above a few thousand rows | `raft/stats/weighted_mean.cuh`, via `preProcessData` (olsFit, ridgeFit) | documented (L1-h) |
| L1 #87 | lstsq takes int sizes and sums workspace sizes in int | `raft/linalg/lstsq.cuh` | refused above INT32_MAX |

## Python cuML

| leg | behaviour | rkt-cuml |
|---|---|---|
| 4 #26 | `AgglomerativeClustering` converts float64 to float32 without warning, which can merge distinct points | float64 refused |
| 4 #26 | the docstring's knn metric restriction is not checked | euclidean only |
| A2 #34 | `adjusted_rand_score` truncates int64 labels to int32 without a warning: [0, 0, 2⁴⁰, 2⁴⁰] against [0, 0, 1, 1] scores 0.0, not 1.0 | int64 labels remapped |
| A2 #34 | `silhouette_score` lets a 1e20 float32 row through and returns NaN, where sklearn gives 0.593 | refused |
| A2 #34 | `trustworthiness` passes a 1e20 float32 entry into the illegal address above | refused |
| B1 #50 | transform is not bitwise repeatable where neighbour distances tie: three transforms of digits' last 360 rows differ in Python, and ours differ in 54 rows by up to 0.345; a 0.01 jitter makes both repeatable | brute-force knn tie order | documented; L6 checks the digits transform on jittered rows (B1 r0) |
| B2 #51 | learning_rate_method='adaptive' (the default) silently overrides n_neighbors and early_exaggeration | `cuml/manifold/t_sne.pyx` | 'auto' not offered (B2-c) |
| B3 #27 | default n_neighbors max(n/10, 1) is 1 below 20 rows: an all-zero embedding without error | `spectral_embedding.pyx` | default floored at 2, s14 |
| B3 #27 | no sign rule (sklearn flips each column to a positive largest entry) | `spectral_embedding.pyx` | sign rule in the shim (B3-e) |
| L1 #87 | one-column X goes to a CuPy SVD, which disagrees with olsFit in the last bits | `linear_regression.pyx` | bound to olsFit |
| L2 #88 | `Ridge` accepts α = nan (NaN coefficients) and α = inf (zero coefficients); it refuses only α < 0 | `ridge.pyx` | refused |
| L2 #88 | `solver='auto'` with one column uses a CuPy SVD, which differs from `ridgeFit` in the last bits | `ridge.pyx` | bound to `ridgeFit` |
| L3 #89 | `ElasticNet`/`Lasso` accept α NaN/inf and l1_ratio NaN (zero coefficients), tol ≤ 0 or NaN (runs to max_iter) and max_iter ≤ 0 (zeros, n_iter 0) | `elastic_net.py`, `lasso.py` | refused |
| L3 #89 | the docstring says tol checks the dual gap; the code doesn't. There is no warning at max_iter. | `elastic_net.py`, `cd.pyx` | documented; n-iter reported |
| L4 #90 | `LogisticRegression` accepts C ≤ 0 or NaN (C = 0 is a ZeroDivisionError, C = −1 garbage, NaN zeros), `l1_ratio` NaN (zeros), `max_iter` ≤ 0 (zeros, n_iter 0) and `linesearch_max_iter` ≤ 0 (zeros) | `logistic_regression.py`, `solvers/qn.pyx` | refused (#5, #6, #9, #10) |
| L4 #90 | a negative class weight gives an intercept of 6.9e307 | `common/classification.py` | refused (#14) |
| L4 #90 | `l1_ratio` is silently ignored with `penalty='l2'` | `logistic_regression.py` | refused (#7) |
| L4 #90 | binary `predict_log_proba` is log(predict_proba), −inf where a probability underflows | `logistic_regression.py` | stable log-sigmoid and log-softmax, finite (L4-i) |
| L5 #91 | `sgdFit` with `fit_intercept` centres the 0/1 labels of the log and hinge losses before the loss: silently wrong on imbalanced classes (hinge accuracy .67 at a 5% minority, sklearn 1.0) | `sgdFit` | ones column, intercept a penalised coefficient (L5-a, L5-c) |
| L5 #91 | the hinge gradient assumes −1/+1 labels; `MBSGDClassifier` passes 0/1, so 0-rows have zero gradient (accuracy .50 on a separable set) | `sgdFit`, `MBSGDClassifier` | −1/+1 targets in the shim |
| L5 #91 | `MBSGDClassifier.predict` thresholds the raw log-loss score at 0.5, not the sigmoid (breast cancer standardised .919 vs .958) | `MBSGDClassifier` | decision thresholded at 0 |
| L5 #91 | hinge's stopping test compares the summed loss, n times the others: the early stop's scale depends on n | `sgdFit` | tol passed through, documented (L5-r) |
| L5 #91 | the float64 log loss evaluates log(1 − p) with `logf`, and log(p) unclamped (inf at saturation) | `sgdFit` log loss | the gate's objective is computed stably in double |
| L5 #91 | `initShuffle` reseeds `std::mt19937` with 0: `srand` and any seed have no effect | `sgdFit` `initShuffle` | `#:random-state` permutes the copy in the shim (L5-e) |
| L5 #91 | adaptive's learning-rate floor 1e-6 is absolute, which breaks scale invariance | `sgdFit` | documented; the scale law covers constant and invscaling only |
| L5 #91 | the batch counter t is stored in the float type: in float32 it stalls at 2^24 batches (invscaling freezes) | `sgdFit` | documented |
| L5 #91 | Python mutates the caller's F-order X and y during fit (centres, restores; max diff 5.6e-17) | `MBSGDRegressor` | the shim fits a copy; X and y bitwise unchanged |
| L5 #91 | divergence is returned silently: float64 huge finite (1e37), float32 NaN | `sgdFit` | refused by the post-solve gate (L5-d) |
| L5 #91 | batch_size < 0 aborts (RMM overflow), a huge one OOMs, 0 returns zeros; epochs ≤ 0 return zeros | `sgdFit` | refused; batch size clamped to n |
| L5 #91 | eta0 ≤ 0, alpha ≤ 0 and l1_ratio outside [0, 1] are accepted by the C++; Python accepts NaN alpha, eta0 and power_t | `sgdFit`, `MBSGD*` | refused (L5-g, L5-i) |
| L5 #91 | `sgdPredict` and `sgdPredictBinaryClass` assert n_rows > 1 | `sgdPredict`, `sgdPredictBinaryClass` | gemmPredict and a threshold job (L5-j) |
| L5 #91 | `MBSGDClassifier` accepts a single class silently (coef 0) and ignores l1_ratio unless the penalty is elasticnet | `MBSGDClassifier` | one class refused (L5-k); l1-ratio range-checked always (L5-o) |
| L5 #91 | `sgdFit` counts X's elements in a 32-bit int: a float32 X of (2^30 + 1) × 2 fits coef[1] = 2.35e-41 (control at 2^29 + 1 correct) | `sgdFit` | X of more than 2^31 − 1 elements (ones column counted) refused before any allocation (L5-q) |
| V0 #168 | `SmoSolver::Solve`: an outer iteration in which no α changes never resets `KernelCache`'s state, so the next `InitWorkingSet` asserts "Working set has already been initialized!"; reached by tol ≤ 0 (14 s f32, 37 s f64 at 300×4) and by non-finite kernels (poly degree 40, rbf γ 1e30). Python raises RuntimeError | `SmoSolver::Solve` | tol and the kernel bound refused before the fit; the assert rewritten as "raise #:tol" (U1) |
| V0 #168 | NaN or inf in X: `svcFit` returns silently (n_s 2, b −0, non-finite decisions); the NaN-diff THROW does not fire | `svcFit` | refused (U2) |
| V0 #168 | C ≤ 0 or NaN, all-zero weights, or a class whose rows all have zero weight give a silent model with no support vectors and b = mean(±y); negative weights run silently. Python accepts C ≤ 0, negative weights and a zero-weight class | `svcFit`, `SVC` | refused (U3) |
| V0 #168 | gamma < 0 in f32: b 2.06e15, non-finite decisions, no error; `svrFit` in float64 too (V1 #169: b 2.3e7 f64, 1.4e7 f32, n_s 300) | `svcFit`, `svrFit` | refused (U4) |
| V0 #168 | f32 rbf with ‖x‖² ≈ 2¹²⁵: a silent degenerate fit (K ≡ 1-like, n_s 282, b 1.0) | `svcFit` | rows above `most_row_norm` refused (U5) |
| V0 #168 | a NaN decision predicts `labels[1]` in C++ (`val + b < 0`) and `classes_[0]` in Python (`res >= 0`) | `svcPredict`, `SVC.predict` | X refused when non-finite; the threshold is `>= 0` in the shim (U6) |
| V0 #168 | Python 26.08 accepts degree 2.5 (`KernelParams.degree` is an int) | `SVC` | refused (U7) |
| V0 #168 | the cache size changes the SMO path: on dyadic blobs (120×3, 300×4, 1000×8, 4 seeds, 4 kernels, 2 dtypes) a 1 MiB cache gave another fit than 1024 MiB in 96/96 cases, and 100 MiB in 32/96 (every 1000×8 case; 1024 and 4096 agree in all); n-iter differs (438 against 651, float32 linear 300×4), max \|Δdecision\| 0.020 for linear, poly and rbf, 6.6 for sigmoid; each fit still passes K (gap ≤ 0.9995 tol), so it is another tol-solution, not rounding (U8) | `svcFit` (`KernelCache`) | documented; D2 is bitwise for caches that hold the kernel, K for small ones |
| V0 #168 | `raft::cache::Cache` sizes its store as int(MiB·2²⁰/(sizeof(T)·n))·n in int: 16384 MiB (float32, 300 rows) and 1e6 MiB (float64, 300 rows) wrap to bad_alloc of 2⁶⁴ − 16384 and 2⁶⁴ − 16575915008 bytes; a wrap to a small positive size would give a store too small for its writes. The cache is allocated in full: the default 1024 MiB takes 1 GiB of device memory per fit (U9) | `svcFit` (`raft/util/cache.cuh`) | a cache-size whose index overflows int32 is refused (`require_cache`) |
| V1 #169 | NaN or ±inf in y: `svrFit` fits silently (n_s 270 and 273, finite predictions); Python refuses ("Input y contains NaN / infinity") | `svrFit` | refused (U10) |
| V1 #169 | ε NaN, ±inf, or one that narrows to inf (float32 1e39): n_s 0, b NaN, NaN predictions; ε 1e30 gives b −0, not mean y; ε < 0 fits silently (n_s 270). Python accepts all four; sklearn refuses them | `svrFit`, `SVR` | refused (U11) |
| V1 #169 | a fit with no support vectors has b = mean(y) (−mean of f over 2n), outside the optimal [max y − ε, min y + ε] for skewed y: b −0.0238 against sklearn's midpoint −0.1326 (half-width 6e-5·range) | `svrFit` (`Results::CalcB`) | refused before the fit by the exact first-gap predicate (U12) |
| V1 #169 | \|y\| + ε past T's range overflows f's initialisation: b +inf, silently (float32 y 3e38, ε 1e38) | `SmoSolver::SvrInit` | refused past max\|y\| + ε > `most_kernel_value<T>` (U13) |
| V1 #169 | tol 0 with `svrFit` gives no return in 240 s in either dtype, without U1's throw (`svcFit` threw at 14 s / 37 s); C = +inf runs 30.0M updates in 136 s (float32) and 5.0M in 59 s (float64) | `svrFit` | refused before the fit |
| V2 #170 | PRECOMPUTED indexes kernel rows as int `src_row + src_col·n_rows`: predict with m·n > 2³¹−1 dies with cudaErrorIllegalAddress (64-row matrix, m 4·10⁷, float32; m 10⁶ correct). The fit tile has the same index for n ≥ 46341 (`kernelcache.cuh:723`, by reading) | `svcPredict` (`svc_impl.cuh:298`), `KernelCache` | `require_index` on (m, n) at predict and (n, n) at fit (U14) |
| V2 #170 | PRECOMPUTED predict skips the column assert (`svc_impl.cuh:241-242`), so `support_idx` indexes X's columns unchecked: an out-of-bounds read when X has no more columns than the largest support index. Python checks `n_features_in_` | `svcPredict` | the column check against `n-features-in`, and the shim refuses a support index outside X's columns (`first_outside`) (U15) |
| V2 #170 | NaN or ±inf in the kernel matrix fits silently, with non-finite predictions; Python and sklearn refuse | `svcFit`, `svrFit` | refused (U16) |
| V2 #170 | no symmetry check: one asymmetric entry fits silently; a strongly asymmetric matrix (K + ½N(0,1)) gives no return in 240 s (float32 svc and svr), a silent fit (float64 svc) or U1's abort (float64 svr). Python and sklearn accept it | `SmoSolver` | refused, naming the first asymmetric pair (U17) |
| V2 #170 | Python cuML computes `'scale'` γ on the kernel matrix (ZeroDivisionError on a constant one; sklearn accepts it) and accepts γ −1, degree −2 or 2.5 and coef0 NaN with precomputed (sklearn refuses) | `SVMBase._get_gamma`, `SVC`, `SVR` | validated as sklearn does, never resolved (U18) |
| V3 #171 | OvO with `'precomputed'` raises "Precomputed kernel matrix must be square, got shape (191, 300)": `SVC` sets no `pairwise` tag, so `OneVsOneClassifier` slices the rows of the kernel matrix and not its columns. OvR fits | `SVC._fit_multiclass` | G[rows, rows] sliced per pair in the shim (U19) |
| V3 #171 | a `class_weight` dict for k ≥ 3 is re-applied to each binary estimator's 0/1 labels: with integer labels weight[0] goes to each pair's first class and weight[1] to its second, silently (reproduced bitwise for OvO and OvR); other labels raise "The classes, [0, 1], are not in class_weight". 26.12 weighs each class once: 0 of 300 predictions differ from sklearn (32 in 26.08) | `SVC._fit_multiclass` | global class weights, a row's multiplier its class's for the whole fit (U20) |
| V3 #171 | `'balanced'` for k ≥ 3 is recomputed per binary fit (OvO n_pair/(2·n_c); OvR n/(2·n_c) and n/(2·n_rest)), while `class_weight_` reports n/(k·n_c). 26.12 uses n/(k·n_c): 0 of 300 predictions differ from sklearn (4 in 26.08) | `SVC._fit_multiclass` | global n/(k·n_c) over all rows (U21) |
| V3 #171 | `sample_weight` is ignored for k ≥ 3 (the decision is bitwise the unweighted fit), and with it the folded class weights; the only notice is a CUML logger line, not a Python warning. 26.12 honours it: 0 of 300 predictions differ from sklearn (13 in 26.08) | `SVC._fit_multiclass` | honoured: each binary fit takes its rows' weights (U22) |
| N0 #118 | `kneighbors()`: self is swapped to column 0 only when some row has an exact 0 at column 1, and column 0 is then dropped unconditionally; self is kept in 7 of 2000 rows (cosine) and 4 of 2000 (correlation) on data offset to 1000 with 16 columns. 26.12 also leaves rows out of order: cuVS no longer sets a float32 row's expanded distance to itself to 0 (24 of 400 uniform 2-column rows above 0, 141 of 400 normal 16-column rows, up to 3.4e-3; none in 26.08), and the swap writes the displaced neighbour's distance into self's place, so 30 of 400 clustered rows come back unsorted (0 in 26.08); the self-search twin sorts Python's rows (U-N1) | `NearestNeighbors.kneighbors` | dropped by index (N0-g) |
| N0 #118 | `kneighbors()` with n_neighbors = 0 searches 1 and launches `check_zero_kernel`, which reads `D[row·1 + 1]` past the end; returns (n, 0) (U-N2) | `NearestNeighbors.kneighbors` | k = 0 refused |
| N0 #118 | `two_pass_precision` indexes the query by training indices, returns squared values for euclidean (0.399 where the exact value is 0.221) and reorders them; with 20 queries on 10 training rows it returns garbage silently (U-N3) | `NearestNeighbors` | not offered (N0-q) |
| N0 #118 | k > n silently pads with index −1 and FLT_MAX (U-N4) | `brute_force_knn` | refused |
| N0 #118 | a non-finite query, or ‖x‖² past FLT_MAX under L2, gives index 4294967295 and distance 1.8e19; NaN or inf in X silently drops the row (U-N5) | `brute_force_knn` | refused (steps 7–8), index range checked after the search (N0-h) |
| N0 #118 | Lp with p = +inf returns 1.0 everywhere; p ≤ 0 or NaN gives inf, 0 or NaN silently; p = 1e-3 gives inf (U-N6) | `brute_force_knn` | p refused below 1; +inf.0 searched as chebyshev |
| N0 #118 | cosine on zero or underflowing rows gives NaN and a repeated index 0; correlation on a constant row gives −inf, all NaN at d = 1; Jensen–Shannon with negative entries gives NaN; hellinger, kl, hamming and russellrao run on dense input with NaN or constant output (U-N7) | `brute_force_knn` | refused |
| N0 #118 | empty X gives cudaErrorInvalidValue from `coalesced_reduction`, not a check (U-N8) | `brute_force_knn` | refused |
| N0 #118 | `brute_force_knn` leaks its `new`-ed `id_ranges` when the search throws (read from `knn.cu`) (U-N9) | `brute_force_knn` | the checks keep it from throwing, a forged result included (kneighbors re-checks the result); out of memory still reaches it |
| N0 #118 | Jensen–Shannon computes J slightly below 0 for near-identical rows and returns √J = NaN, ranked first: referee "offset 400x3/40 seed 1", query row 18 (0.60595363 0 0.39404637) against fitted row 116 (0.60593241 0 0.39406759); also "clustered 400x3/40 seed 1", query row 8 against row 139 (U-N10) | `brute_force_knn` | clamped to 0 |
| N1 #119 | IVF pads short results with ±inf and a repeated in-range index; a row with no candidates returns an arbitrary row (U-N11) | `approx_knn_search` (ivfflat, ivfpq) | a row with a non-finite distance refused, naming the row and the count held (N1-f) |
| N1 #119 | IVF rows are unsorted for k > 256: 200 of 200 queries, sets equal to brute's (U-N12) | `approx_knn_search` | a stable segmented sort per row after every IVF search (N1-g) |
| N1 #119 | ivfflat search with k = 0 raises SIGFPE and the process dies (U-N13) | `approx_knn_search` | k = 0 refused |
| N1 #119 | IVF correlation: recall 0.36 at full probe, distances off by up to 0.6, and the caller's X and query left changed after the in-place "revert" (U-N14) | `approx_knn_build_index`, `approx_knn_search` | correlation refused under IVF (N1-e) |
| N1 #119 | `rbc_build_index` `new`s the ball-cover index before `build`, so a throw in `build` leaks it (U-N15) | `rbc_build_index` | every input `build` refuses is refused first; an allocation failure inside the build still leaks |
| N1 #119 | rbc misses true neighbours by up to 39% relative on σ 1e-3 clusters (n 20000), so "exact" holds only to the expanded-L2 ε (U-N16) | `rbc_knn_query` | documented; A8 tests the set law at N0's euclidean ε |
| N1 #119 | rbc accepts d ≥ 4 at build and throws at query; k > ⌊√n⌋ throws; k = 0 gives cudaErrorInvalidValue. Python checks d only at kneighbors (U-N17) | `rbc_build_index`, `rbc_knn_query` | d > 3 and k = 0 refused at fit; width > ⌊√n⌋ searched by brute force (N1-h) |
| N1 #119 | ivfpq has no bound on M (65536 → cuSOLVER geqrf error); nprobe < 0 is silently a full probe (U-N18) | `approx_knn_build_index` | M above d and nprobe below 1 refused (N1-j) |
| N1 #119 | ivfpq throws a raw RAFT failure ("`pq_bits * pq_dim` must be a multiple of 8") when M times n-bits is not a multiple of 8, with M 0 meaning its own `calculate_pq_dim` (d = 3 at n-bits 5, d = 1 at n-bits 6); cuML's docs promise any n-bits 4 to 8 (U-N21) | `approx_knn_build_index` | refused before the build in Racket and natively, with cuVS 26.8.1's heuristic for M #f |
| N1 #119 | ivfflat with cosine on 1 column throws a raw RAFT failure ("Cosine metric requires more than one dim", `ivf_flat_build.cuh:405`); ivfpq and every other IVF metric take 1 column (U-N22) | `approx_knn_build_index` | refused before the build in Racket and natively: "metric 'cosine: algorithm 'ivfflat: X: expected at least 2 columns, got 1" |
| N1 #119 | IVF builds are not reproducible and take no seed (a note, not a bug) (U-N19) | `approx_knn_build_index` | documented; IVF tests use recall bars, never twins (N1-o) |
| N1 #119 | rbc returns rows of index 2⁶³−1 at distance inf, silently, for widths 1025 to ⌊√n⌋ (probed at n 1.1M d 3 and n 1.3M d 2; Python cuML returns the same garbage) (U-N20) | `rbc_knn_query` | widths above the lesser of ⌊√n⌋ and 1024 searched by brute force (`most_rbc_width`); gtest `RbcWidth` at n = 1025² |
| N1 #119 | an ivfpq search throws `cudaErrorInvalidValue` from `detail/jit_lto/AlgorithmLauncher.cpp:47` (`cudaLaunchKernelExC`) on legal input, depending on earlier calls in the same process. In a fresh process, five float32 ivfpq fits with nprobe = nlist, each searching its own first row for k = 1: euclidean at (n 512, d 3, nlist 1), (512, 3, 1), (512, 3, 2), (512, 2, 3), then sqeuclidean at (512, 3, 1); the fifth search throws in Python cuML 26.08 and 26.12 (2 of 2 fresh processes each) and in Racket. The same steps at 32 rows with 4 bits fail alike. Of 100 random fits of 512 to 519 rows, 16 searches fail, the same 16 in both releases. In 26.08 it was first seen on fits of 1 to 3 rows, which 26.12 refuses (U-N29). 26.12 throws from `rtcx-src/src/algorithm_launcher.cpp:50`. Each step alone passes; later calls run. Not filed upstream (repo rule) (U-N23) | `approx_knn_search` | not refusable (no single call's input triggers it); reaches Racket as an `exn:fail:cuml` of kind `'cuda` named for the caller, the index stays releasable and nothing leaks; pinned in `neighbors-ivfpq-launch-test.rkt` and the raw IVF twin (`neighbors-rbc-twin-test.rkt`) so an upstream fix is noticed |
| N2 #120 | The radius search prunes by the build's expanded-L2 landmark distances, so it drops true neighbours, the query itself included. σ 1e-3 clusters, n 20000, 500 queries: offset 0, r 1e-3 misses 4065 of 112156 pairs; offset 1000, r 0.1 misses 194731 of 548417, and 86 rows lack themselves; at r 1e-3, 419 of 500 rows. Never an extra pair. Python cuML returns the same (U-N24) | `rbc_radius_neighbors_graph` (cuVS `ball_cover::eps_nn`) | searched at r + δ, candidates filtered by the exact float32 rule (N2-a); pinned in `neighbors-radius-twin-test.rkt` |
| N2 #120 | Lanes past a landmark's size carry the sentinel float(INT64_MAX) as distance, counted in range once fl32(r)² ≥ 2⁶³ (r ≥ 3.0370004e9): degree 768 on 400 rows, 1840 duplicates of 3840; reads other landmarks' entries (past the array for the last one, read from source). Python returns it for inf and 1e20 (U-N25) | `eps_nn` | refused (S7) |
| N2 #120 | Python accepts a NaN radius and returns an empty graph (U-N26) | `NearestNeighbors.radius_neighbors_graph` | radius refused (R4, S3) |
| N2 #120 | The candidate column is cast to `uint32` (`R_1nn_cols`), so n ≥ 2³² would wrap; latent (U-N27) | `eps_nn` | `require_index` bounds n·d by 2³¹−1 |
| N2 #120 | The build sets landmark i's radius to `R_1nn_dists[R_indptr[i+1]−1]`, so when landmark 0 owns no rows it reads the 4 bytes before `R_1nn_dists`, and the build faults (`cudaErrorIllegalAddress`) when they are unmapped. Landmark 0 empties when it duplicates another landmark, and on distinct rows when expanded-L2 rounding hands its own row to a neighbour (σ 1e-3 clusters, n 4000: d 1 at offset 1000 in 5 of 5 seeds, d 2 at offset 100 in 1 of 5). An empty landmark i > 0 reads landmark i−1's last entry, in bounds; an empty landmark's radius only gates a scan of zero rows (U-N28) | `rbc_build_index` (cuVS `ball_cover::detail::compute_landmark_radii`) | `built_rbc` builds over a resource that puts a zeroed 256-byte pad before every allocation, so the read sees 0; every rbc fit and temporary radius index goes through it |
| bump #194 | cuVS 26.12 refuses an ivfpq build whose codebooks have more centroids than training rows (`kmeans_balanced_build_clusters_impl.cuh`: "The number of centroids must be strictly positive and cannot exceed the number of training samples"), and cuML trains on half the rows: least rows accepted are 32 at 4 bits, 64 at 5, 512 at 8 (256 there when nlist is over 128). 26.08 built from 1 row. Python cuML 26.12 raises a `ValueError` naming the least rows first (U-N29) | `cuvs::cluster::kmeans_balanced::helpers::build_clusters` | reaches Racket as cuVS's own `exn:fail:cuml`, kind `'logic`; no refusal of ours yet; the fixtures hold enough rows |

## Tooling

Resyntax at `resyntaxRev` (`nix/racket-tools.nix`), the devshell's and CI's.

| found | behaviour | repro | rkt-cuml |
|---|---|---|---|
| V0 #175 | a file that unquotes inside a quasiquoted hash literal is skipped whole ("source-analyze: visit is missing original path"), and `resyntax analyze` still exits 0; the same file with `(hasheq 'a x)` is analysed | ``#lang racket/base`` ``(define x 1)`` ``(list `#hasheq((a . ,x)))`` | `scripts/resyntax.sh` fails on a `skipping` line with nothing after the path, followed by ` encountered an error during …`, naming the file and the error (`resyntax-skip-test.rkt`); tables build hashes from quasiquoted association lists (`svc-refusal-test.rkt`) |
