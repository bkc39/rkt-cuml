# rkt-cuml layout: the owner's decisions so far

1. **A multi-package repository, typed-racket style.** Every package uses
   `(define collection 'multi)` and adds modules to the one `cuml/`
   collection:

   | Package | Holds | deps |
   |---|---|---|
   | `cuml-core-lib` | `cuml/core`: shared infrastructure for the family packages | base, raft |
   | `cuml-<family>-lib` | `cuml/<family>` and its shim loader, e.g. `cuml-cluster-lib` | base, raft, cuml-core-lib |
   | `cuml-lib` | `cuml/main.rkt`, re-exporting `cuml/core` and every family | the -lib packages |
   | `cuml-doc` | the one manual, `cuml/scribblings/cuml.scrbl` | cuml-lib + doc build deps |
   | `cuml-test` | every test, `cuml/tests/...` | everything |
   | `cuml-glmnet-test` | the glmnet parity tests (#131), GPL-2.0-or-later as glmnet is, in no catalog | cuml-test, glmnet |
   | `cuml` | meta package | cuml-lib, cuml-doc |

   A family package never depends on `cuml-lib` or on another family, so
   requiring `cuml/cluster` loads no other family's native library.

2. **Family packages export algorithm-specific procedures** (`kmeans-fit`,
   `kmeans-predict`, `dbscan-fit`, ...) that wrap libcuml. They never export
   a bare algorithm name (`kmeans`, `dbscan`, ...): those are reserved for
   the estimator wrappers in `cuml-lib`, so `cuml/main` re-exports everything
   without a collision.

3. **A scikit-learn-like estimator interface** (`define-generics`) with
   wrappers in `cuml-lib`. The generics live in `cuml-core-lib`, so glmnet
   and other libraries can implement them. Fit is functional: `fit` returns
   a fitted estimator rather than mutating one. The generics are small
   capability generics (`fit`, `predict`, `transform`, ...), with a
   `fit-predict` fallback built from them.

4. **The opaque model-handle helper** (a native object plus its finalizer,
   keeping its resources alive) lives in `cuml-core-lib`.

5. **Scope: clustering** (k-means, DBSCAN, single-linkage agglomerative,
   spectral, HDBSCAN) **and metrics** (`cuml/metrics`: contingency,
   adjusted Rand, silhouette, trustworthiness; leg A2, #34), **then the
   rest of epic #53**: `cuml/preprocessing`, `cuml/decomposition` and
   `cuml/manifold`, plus the table conversion in `cuml-lib`. Neither needs sparse arrays or multi-GPU.
   HDBSCAN's outputs sized by the call use raft's deposit records (rkt-raft
   #22).

6. **cuML is GPU-only.** libcuml has no CPU path, so neither has cuml.

## Decisions recorded in leg 0

- **`exn:fail:cuml` subtypes `exn:fail:raft`** (raft exports the struct with
  `struct-out`), so a raft handler catches cuML's failures. `load-family`
  passes its constructor to `status-checker`, and `define-job` takes it as
  `#:exn`.
- **One library per family**, `libcumlrkt_<family>.so`, entry points
  `cuml_<family>_*`. The common entries are four explicit lines per family,
  not a macro.
- **The cluster shim proves the pipeline only**: the ABI handshake,
  `cuml_cluster_libcuml_version` ("26.12.00", formatted at compile time from
  `cuml/version_config.hpp` as `raft-version` formats RAFT's) and
  `ML::Datasets::make_blobs`, bound both as a job (`define-job`) and as a
  short call (`with-array-views #:resources` + `status-checker`), so both
  downstream paths raise `exn:fail:cuml`. `blobs` (the job) and
  `blobs/short-call` live in `cuml/cluster/private/blobs.rkt`; nothing is
  public but `exn:fail:cuml`.
- **The failing-call tests use the shim's refusals** (`n-clusters` 0, an
  int32 `out`): `make_blobs` raises for no input the shim lets through.
  Zero rows, zero features and more clusters than rows all succeed, so the
  first test that carries a message from cuML itself comes with the first
  estimator.
- **`cuml/cluster` requires its loader** although it exports nothing yet, so
  `(require cuml/cluster)` loads the shim and checks the ABI.
- **Collection-level `info.rkt` files** sit in the deepest directory that
  needs them (`cuml/scribblings`, `cuml/cluster`, `cuml/tests`), so no two
  packages ship `cuml/info.rkt`.
- **The meta package `cuml`** depends on and implies cuml-lib and cuml-doc,
  not cuml-test, as typed-racket's does.
- **The flake reuses rkt-raft's** `nix/treefmt.nix`,
  `packages.{rapids,shim,raft-dev,python-twins}` and its docs-dependency
  inputs (polars, datasets) through `rkt-raft.inputs`, so the pins are
  raft's. rkt-raft follows this flake's nixpkgs and treefmt-nix, both at
  raft's locked revisions, so its store paths are unchanged. The Racket
  tools (fmt, review, pretty-expressive, threading-lib) are pinned in this
  repo's own `nix/racket-tools.nix`.
- **Not carried over from rkt-raft yet:** the bounded death-test gate (no
  death tests).

## Decisions recorded in leg 1 (k-means, #6)

- `cuml/cluster` exports `(struct-out kmeans-result)`, `kmeans-fit`,
  `kmeans-predict`, `kmeans-transform` and `kmeans-score`, with no runtime
  contracts. The bodies live in `cuml/cluster/private/kmeans.rkt`; the three
  shim entries are jobs (`define-job ... #:exn exn:fail:cuml`), with no
  short call.
- The shim allocates every output after its checks and hands it back in a
  raft deposit record (fit: centroids and labels; predict: labels;
  transform: distances), so no refusal leaves an allocation behind; score
  is its own entry with a scratch label vector. The Racket body opens the
  deposit on the call's resources and adopts its regions. The init names
  map to the shim's codes in one `match`.
- The shim's refusals run in a fixed table order, first refusal wins, before
  the GPU is touched; an empty matrix has no layout to check.
- The decisions posted on #5, each with the recommended answer:
  - **Q-A.** Reversed in review: the shim refuses `tol` <= 0 and a negative
    `oversampling-factor` itself, before allocating, in the repo's wording
    (`tol: expected greater than 0, got 0`); cuVS refused them only after
    the outputs were allocated.
  - **Q-B.** `#:random-state` defaults to 0.
  - **Q-C.** `#:n-clusters` is inferred from a matrix `#:init`; an
    explicit mismatch is refused.
  - **Q-D.** Column-major or strided input is refused; nothing is copied.
  - **Q-E.** predict, transform and score take centroids, not a
    `kmeans-result`.
  - **Q-F.** There is no `'k-means||` alias.
  - **Q-G.** Failures before the shim (raft's view packer, define-job's
    contract errors) stay non-cuML until the contracts leg.
  - **Q-H.** All-zero, negative or NaN weights pass through, documented.
  - **Q-I.** No `kmeans-fit-predict`.
  - **Q-J.** `#:n-init 'auto` with a matrix init is 10.
  - **Q-K.** `kmeans-transform` returns squared distances, as the entry
    says.
  - **Q-L.** The float32 twin allows n_iter to differ by 1, with ARI >= 0.99
    when it does.
  - **Q-M.** `kmeans-result` is exported with `struct-out`.

## Decisions recorded in leg 2 (estimators, #7)

- `cuml/estimator` (cuml-core-lib) requires only `racket/base` and
  `racket/generic`, so requiring it loads no native library. Five generics,
  one per capability: `gen:estimator` (`fit`, `fitted?`,
  `estimator-params`, `estimator-set-params`), `gen:predictor` (`predict`),
  `gen:clusterer` (`fit-predict`, falling back to predict after fit for a
  predictor and to `raise-support-error` otherwise), `gen:transformer`
  (`transform`, `fit-transform` falling back to transform after fit) and
  `gen:scorer` (`score`).
- The `kmeans` estimator lives in `cuml-lib/cuml/private/kmeans-estimator.rkt`
  over the `/who` forms of leg 1's procedures, which
  `cuml/cluster/private/kmeans.rkt` provides and `cuml/cluster` does not
  export; `define/who` (`cuml/core/private/define-who.rkt`) defines each
  public procedure and its `/who` form from one header, and the estimator
  takes its hyperparameters from the same module's `kmeans-params` table
  (`define-hyperparameters`, see "Hyperparameter tables" below).
- The decisions posted on #5 (comment 6245375667), each with the recommended
  answer:
  - **Q-A.** `cuml` exports the bare `fit`, `predict`, `transform`,
    `score`, `fit-predict`, `fit-transform` and `fitted?`, and
    `gen:scorer`/`scorer?` keep that name. `(require cuml glmnet)` needs an
    `except-in` for `predict` until glmnet implements `gen:predictor`.
  - **Q-B.** `fit-predict` is on its own `gen:clusterer`, not on
    `gen:predictor`.
  - **Q-C.** `fit-predict` returns the labels only.
  - **Q-D.** Errors name the generic that was called (`fit:`), through the
    private `/who` procedures.
  - **Q-E.** Every parameter update gives an unfitted estimator; an empty
    update is a clone.
  - **Q-F.** `#:resources` is a constructor keyword, `#f` meaning the
    calling thread's `current-device-resources` at each call; the estimator
    records no resources at fit. Revised by the hyperparameter tables' Q-A:
    it is a setting, kept outside `estimator-params`.
  - **Q-G.** The fitted state is `kmeans-model`, the `kmeans-result` or
    `#f`.
  - **Q-H.** `estimator-set-params` takes a hash. Revised by the
    hyperparameter tables: it also takes each parameter as a keyword, which
    wins over the same key in the hash.
  - **Q-I.** `n-clusters` is resolved when the estimator is built.
  - **Q-K.** `cuml/estimator` stays in cuml-core-lib; a `cuml-estimator-lib`
    with deps `("base")` is a follow-up if glmnet adopts the interface.
  - **Q-L.** k-means' `fit` and `score` ignore `y`.

## Hyperparameter tables (#7, PR #16)

- `define-hyperparameters` (`cuml/core/private/hyperparameters.rkt`)
  defines a family's `<algorithm>-params` once: its keys in order, each
  default (which may read earlier keys, unless it is `#:fixed`) and its
  `#:fixed` keys. `define/who` takes the table as `#:hyperparameters`, and
  `define-estimator` (`cuml/private/estimator-support.rkt`) builds the
  estimator wrapper over it; the keywords, defaults, printer and
  `estimator-set-params` come from the one table.
- The owner's answers, each the recommended one:
  - **Q-A.** Execution settings (`#:resources`, k-means'
    `#:max-samples-per-batch`) stay constructor keywords, stored outside
    `estimator-params`; `#f` reads the current value at each call.
  - **Q-B.** The linkage table is `single-linkage-params`.
  - **Q-C.** A misspelt keyword at a static call of a `-params` procedure, a
    `define/who` name with a table or an estimator constructor is a syntax
    error; as values they stay procedures with Racket's runtime keyword
    error.
  - **Q-D.** Nothing is recomputed on a base: `(kmeans-params base #:init M)`
    keeps `base`'s `n-clusters`.
- **H13** (batch invariance, the go/no-go for `current-batch-samples`):
  go. On the integer grids every batch size (1, 7, 63, 64) gives
  bit-identical fits, labels, distances and scores. On 4096-row float32 and
  float64 blobs (four inits, n-init 1 and 3, with and without weights,
  batches 7, 100, 4095, 4096 against 32768) no label or n-iter changed at a
  batch size beyond what repeated calls at the default batch show: cuML's
  k-means is not reproducible run to run on these blobs (float atomics).
  Centroids and inertia are not bit-identical; the largest relative
  deviation was 8.1e-6 (float32), the same order as run to run. In one of
  four test runs, float32 random n-init 1 weighted at batch 100 departed in
  3 of 3 reruns while 3 default refits agreed; 100 consecutive calls of
  that case at each batch then gave identical labels. A rerun of 5 calls
  per batch found 5 of the 32 blob cases changing labels or n-iter, each
  as much at a repeated batch 32768 as at 7, 100, 4095 or 4096. Decided
  on #16: keep `current-batch-samples` with the relaxed H13; the fallback
  (the batch size back in `kmeans-params`) was not applied.
  - Upstream: cuML 26.08 k-means is not reproducible run to run on one
    input, batch size and `random_state` (the k-means++ n-init 3 winner,
    1-row flips with float32 random init); logged in `plans/upstream-bugs.md`,
    not filed.

## Decisions recorded in leg 3 (DBSCAN, #8)

- `dbscan-fit` (`cuml/cluster/private/dbscan.rkt`) binds cuML's brute-force
  `ML::Dbscan::fit` for float32 and float64 with int32 or int64 labels,
  through one job, `cuml_cluster_dbscan_fit_job`. The deposit helper
  (`deposit-for/who`, `cuml/cluster/private/deposit.rkt`) and the shim's argument
  checks (`shim/cluster/src/support.hpp`) are shared with k-means.
- The hyperparameters are `dbscan-params`; `dbscan-fit` is a `define/who`
  with `#:hyperparameters dbscan-params`, and the `dbscan` estimator, an
  estimator and a clusterer, is a `define-estimator` over it with the setting
  `resources`, so `estimator-params` has no `'resources`.
- The spec's decisions, each with the recommended answer:
  - **Q-A.** `#:out-dtype`, Python's name, on `dbscan-fit` and as an
    estimator parameter.
  - **Q-B.** int32 labels over more than 2^31-1 elements are refused, not
    switched to int64. More than 2^31-1 rows are refused at either
    out-dtype, since raft's `make_monotonic` indexes rows with an `int`.
  - **Q-C.** `'cosine` runs on an n×d scratch copy, so `X` is not modified.
  - **Q-D.** Under `'cosine`, a row whose elements are all zero is refused.
    cuML 26.08's cosine branch normalises by column
    (`vertexdeg/algo.cuh:173-184`), so rkt-cuml does not use it: the scratch
    copy is scaled to unit rows in `X`'s dtype (by the largest magnitude,
    then the 2-norm), and cuML runs euclidean on it with eps' the smallest
    value in `X`'s dtype whose square, rounded in that dtype, reaches
    2 eps, or 8 when eps is 2 or more, so that every pair is a neighbour
    pair there, as in sklearn, which clips cosine distances to [0, 2]. A
    pair at cosine distance exactly eps is a neighbour pair when the unit
    rows are exact in the dtype, as one-hot rows are. Otherwise, as with any
    floating-point DBSCAN, pairs whose distance is close to eps may fall on
    either side; the tolerance is relative and grows with the number of
    columns, about 1e-5 at 1024 float32 columns.
  - **Q-E.** Non-finite `X` is passed through, and its rows are noise.
  - **Q-F.** `eps` must be finite and positive, so `+inf.0` is refused, as
    are `min-samples` below 1.
  - **Q-G.** `eps` is the exact double for float64; under `'cosine` the
    unit rows and eps' are in `X`'s dtype.
  - **Q-H.** Core-sample indices are always computed.
  - **Q-I.** `'rbc` is deferred to #17.
  - **Q-J.** `dbscan-result` has no cluster count.
- A batch size that cuML would compute as 0, explicit or automatic, is
  refused, since cuML divides by it (SIGFPE).

## Decisions recorded in leg 4 (single linkage, #9)

- `single-linkage-fit` (`cuml/cluster/private/linkage.rkt`) binds
  `ML::linkage::single_linkage` for float32 under the euclidean metric, at
  both connectivities, through one job, `cuml_cluster_single_linkage_fit_job`.
  It returns the labels and the children; the shim sorts each child pair
  ascending on the device before the deposit.
- The hyperparameters are `single-linkage-params`, whose `linkage` is
  `#:fixed` at `'single`. `single-linkage-fit` is a `define/who` with
  `#:hyperparameters single-linkage-params`, so it takes no `#:linkage` and
  refuses another `linkage` in `#:params` before `X` is read. The
  `agglomerative-clustering` estimator, an estimator and a clusterer, is a
  `define-estimator` over it with the setting `resources` and
  `#:no-sample-weight`; its constructor keeps `#:linkage`, and the fit
  raises the refusal under the generic's name.
- The spec's decisions, each with the recommended answer:
  - **Q-A.** Euclidean only; other metrics are refused by name (#22).
    cuVS 26.08 fails every other metric under pairwise and joins knn
    components by L2 whatever the metric.
  - **Q-B.** float64 is refused, not converted.
  - **Q-C.** Each child pair is sorted ascending, as in scipy's `Z`.
  - **Q-D.** cuML's label numbering is kept: the k cluster roots, by
    descending node id.
  - **Q-E.** A row with a NaN or an infinity, or a squared norm above
    2^125, is refused with one scan of `X`, so every expanded distance
    stays finite.
  - **Q-F.** Merge distances and sizes are deferred (#23).
  - **Q-G.** One row is accepted.
  - **Q-H.** The default connectivity is `'knn`, as in Python.
  - **Q-I.** The estimator is `agglomerative-clustering`;
    `single-linkage` stays reserved.
  - **Q-J.** The estimator has a `#:linkage` that accepts only `'single`;
    since #7 the check is `single-linkage-fit`'s, over the fixed key.
  - **Q-K.** cuVS's knn joining failure passes through, with a hint in the
    manual; there is no silent retry under pairwise.
  - **Q-L.** `c` takes any int32 up to 2147483617, as Python accepts any
    int.
- Pairwise is refused above 46340 rows, where cuVS's `int` count of n^2
  entries overflows, and knn is refused when its graph of 2nk entries
  passes 2^31-1. Precomputed distances are deferred (#24).

## Decisions recorded in leg 5 (spectral clustering, #10)

- `spectral-clustering-fit` and `spectral-clustering-fit-graph`
  (`cuml/cluster/private/spectral.rkt`) bind the dense and the
  rows/cols/vals overloads of `ML::SpectralClustering::fit_predict` for
  float32, through `cuml_cluster_spectral_clustering_fit_job` and
  `cuml_cluster_spectral_clustering_fit_graph_job`. Both return a
  `spectral-clustering-result` of the labels. The `coo_matrix_view`
  overload is not bound.
- The hyperparameters are `spectral-clustering-params`, whose `affinity` is
  `#:fixed` at `'nearest-neighbors`. `spectral-clustering-fit` is a
  `define/who` with `#:hyperparameters spectral-clustering-params`, so it
  takes no `#:affinity` and refuses another `affinity` in `#:params` before
  `X` is read; `spectral-clustering-fit-graph` adds
  `#:ignoring (n-neighbors affinity)`. The `spectral-clustering` estimator, an
  estimator and a clusterer, is a `define-estimator` over the dense fit with
  the setting `resources` and `#:no-sample-weight`; its constructor keeps
  `#:affinity`, and the fit raises the refusal under the generic's name.
- The spec's decisions, each with the recommended answer:
  - **Q-A.** The precomputed affinity is a separate procedure over three
    vectors and `n-samples`; a dense precomputed matrix is deferred (#28).
  - **Q-B.** The estimator's `#:affinity` accepts only
    `'nearest-neighbors` and refuses `'precomputed` by name (#28).
  - **Q-C.** Self-loops in the graph are refused, with one scan and no
    allocation: cuVS sizes its Laplacian by the diagonal entries, and
    duplicates corrupt it.
  - **Q-D.** Non-symmetric graphs are documented and pinned, not
    symmetrized (#28).
  - **Q-E.** Python's clamps are mirrored: `n-neighbors` to n−1, auto
    `n-components` to min(k, ⌊(n−1)/3⌋); an explicit `n-components` above
    ⌊(n−1)/3⌋ is refused.
  - **Q-F.** Fewer than 4 samples are refused; cuVS segfaults at 2 and 3.
  - **Q-G.** The default `eigen-tol` is `'auto` (0, as in Python), with the
    run-to-run drift on overlapping data documented.
  - **Q-H.** The result is a one-field struct, with room for the embedding
    (#27).
  - **Q-I.** Negative and non-finite weights are refused.
- The graph is refused when its entries and samples pass 2^31-1, and the
  dense path when its kNN graph's n(2k+1) entries would.

## Decisions recorded in leg 6 (native models, #11)

- A fitted model whose state lives in C++ is a `cumlrkt::model`
  (`shim/common/include/cumlrkt/model.hpp`): an anchor (one int32 holding
  its `model_kind`) plus the model's arrays, published as one raft deposit.
  Racket wraps it in a `native-model` (`cuml/core/private/model.rkt`).
  Leg 6 has no public surface and no fitted model; leg 7's HDBSCAN is the
  first, with the member layout the spec's §8 checked against cuML 26.08
  (`CondensedHierarchy` is move-constructible, not move-assignable).
- The spec's decisions, each with the recommended answer:
  - **Q-A.** The model is a raft deposit owner: raft releases it once, on
    its reaper, with the creating handle alive, in every drop order.
  - **Q-B.** Each call runs on the caller's current resources, under a
    native shared lock that release takes exclusively. `use_model` takes
    the call's stream and synchronises it before it unlocks, so a release
    never frees memory that the call's queued kernels still read.
  - **Q-C.** Release frees the opaque members only; region arrays live
    until collected.
  - **Q-D.** Everything is private this leg; it goes public in
    `cuml/core` with docs and examples in leg 7.
  - **Q-E.** The name is `native-model` / `with-native-models`, since
    "handle" already means `raft::handle_t`.
  - **Q-F.** The test object is a test-only `libcumlrkt_probe.so`
    (`CUML_SHIM_PROBE`), built by `cumlrkt_family(... TEST_ONLY)` into the
    shim's `tests` output and never staged.
  - **Q-G.** `call-with-release` is restated in
    `cuml/core/private/release.rkt`; an rkt-raft issue asks for
    `with-release` and an explicit deposit release in `raft/unsafe`.
  - **Q-H.** A concurrent second release returns at once.
  - **Q-I.** The registry is header-only, one per family library; a model
    from another family is refused as "not a model anchor".
- A failed release (for one, under released resources) leaves the model
  live, and a later release succeeds.
- A release whose thread stops running (killed or suspended) mid-release
  is taken over by the next release; a raise rolls the claim back to live; a
  break during a release lets the release finish and is then delivered.
- `define/who`, `define-hyperparameters` and `define-codes` live in
  `cuml/core/private/`, so cuml-core-lib's exported who-first procedures
  are `define/who` forms like every family's, and the lint rule has no
  path exemption.

## Decisions recorded in leg 7 (HDBSCAN, #12)

- HDBSCAN is the first native model: `hdbscan-fit` returns an
  `hdbscan-result` whose `model` holds the condensed tree, the prediction
  data, the core distances and the labels in C++ (`shim/cluster/src/
  hdbscan_model.hpp`, kind `hdbscan` in `cluster_kinds.hpp`), released by
  `cuml_cluster_model_release_job`. `cuml/core` exports the native-model
  surface with its manual page.
- The spec's decisions, each with the recommended answer:
  - **Q-A.** Labels are int64, as cuML returns them, unlike the other
    families' int32.
  - **Q-B.** Prediction data is always built.
  - **Q-C.** `hdbscan-membership-vector` and
    `hdbscan-all-points-membership-vectors` are bound now.
  - **Q-D.** The labels are a model region, so a foreign vector never reaches
    the predict kernel.
  - **Q-E.** The training X is kept by reference, checked against the model's
    shape at each prediction.
  - **Q-F.** The `hdbscan` estimator is a clusterer, not a predictor.
  - **Q-G.** Fit rows are refused above a squared norm of 2¹²⁵.
  - **Q-H.** Empty queries are refused.
  - **Q-I.** Linkage child pairs are sorted.
  - **Q-J.** Unlimited `max-cluster-size` is spelled 0.
  - **Q-K.** n = min-samples is accepted (all noise).
  - **Q-L.** leaf selection and `max-cluster-size` are checked against the
    Python twin only.
  - **Q-N.** `inverse_label_map` is exposed as
    `hdbscan-condensed-tree-selected-clusters`.
- `min-cluster-size` and `max-cluster-size` are refused above 2147483647,
  since cuML's params hold them as `int`.
- Persistence varies in its last bits between identical fits, so the
  determinism laws compare it within 1e-5 and every other output exactly.

## Owner decisions (2026-10-17)

- The repository is `bkc39/rkt-cuml`. Packages start at 0.1 and require
  `("raft" #:version "0.2")`.
- **One native package** carries every family's shim. A package per family
  is deferred (#2).
- **No contracts** in the initial versions of cuml.
- `threading-lib` follows upstream's latest commit. The pin in
  `nix/racket-tools.nix` is upstream HEAD (`e79cfe55`).
- No GPU runner for now (#1). The GPU suite runs locally before each merge.
- No tailnet nix cache in CI; the GitHub Actions cache only.
- The dev shell deletes stale Racket homes aggressively (AGENTS.md).
- The estimator generics live in cuml-core-lib, the wrappers in cuml-lib;
  fit is functional; capability generics with a `fit-predict` fallback
  (layout #3).
- The device-memory test helper calls NVML and the CUDA driver from Racket
  directly.
- On a MIG-partitioned GPU the per-process memory tests SKIP, and the `gpu`
  gate allows that SKIP (`scripts/allowed-skips.txt`).
- The shims build with ASAN and UBSAN as the `shim-sanitizers` flake check.
- A binding census for the clustering family, `scripts/check-bindings.rkt`.

Follow-ups are GitHub issues.

## Owner decisions for epic #53 (2026-10-24)

- **Q-A.** Four new family packages after cuML's namespaces,
  `cuml-metrics-lib`, `cuml-preprocessing-lib`, `cuml-decomposition-lib`,
  `cuml-manifold-lib`, each with its own `libcumlrkt_<family>.so` in the one
  native package; no family depends on another or on `cuml-lib`.
- **Q-B.** The `datasets` table conversion lives in the umbrella `cuml-lib`;
  neither core nor a family depends on `datasets` or `datasets-core`
  (`check-layout.rkt`).
- **Q-C.** The embeddings chapter uses sklearn's digits from `datasets-uci`.
- **Q-D.** An algorithm that is not bit-deterministic under a fixed seed is
  checked by quality metrics plus label agreement, not exact arrays.

## Decisions recorded in leg A1 (#32)

- **A1-a.** The name is `table->device-matrix`; `table` is a `dataset-table?`.
- **A1-b.** The default dtype is `'float32`, raft's and the guide's.
- **A1-c.** `#:layout` is bound, defaulting to `'row-major`.
- **A1-d.** An exact number the dtype cannot hold exactly is refused; inexact
  values are rounded.
- **A1-e.** A missing value is refused; no `#:missing` fill this leg.
- **A1-f.** NaN and infinite flonums pass; the families decide.
- **A1-g.** raft's failures after the scan (released resources, out of
  memory) pass through as `exn:fail:raft` naming raft's own procedure:
  `list*->device-matrix`, or `device-matrix` for a table with no rows; an
  rkt-raft issue asks for a `#:who` on the list uploads.
- **A1-h.** Duplicate columns are refused.
- **A1-i.** A table with no rows gives a `(0 k)` matrix.
- **A1-j.** No one-column `device-vector` companion; a label encoder is a
  follow-up for A3 or A6.
- **A1-k.** A public module `cuml/table`, re-exported by `cuml`, loading no
  cuML family or cuML native library: a re-export facade with `all-from-out` and no lint
  suppression, as `cuml/core` is.
- **A1-l.** The tests build tables by reflection, in `table-data.rkt` only;
  bkc39/datasets is asked for a public constructor.
- **A1-m.** cuml-lib's runtime dependency on datasets-core, whose licence
  covers GPL-2.0-only and CC-BY-4.0 data files, is accepted: data in a
  separate package, not linked code; cuml stays Apache-2.0.
- **A1-n.** `dataset-matrix` and `matrix-of` retire now; `standardized`,
  `standardized-matrix`, `rows`, `rows->matrix` and `dataset-columns` stay
  until A6.
- **A1-o.** datasets-core is pinned through raft's `datasets-src`, one pin.
- **A1-p.** What is numeric is decided from the values, not the metadata's
  `type`.

## Decisions recorded in leg A2 (#34)

- **A2-a.** Each label vector is remapped on the device to dense int32
  codes in ascending order; int32 and int64 are allowed independently, in
  either argument.
- **A2-b.** `contingency-matrix` keeps sklearn's name and returns a
  `contingency-table`: the int64 counts and the sorted distinct row and
  column labels, each in its argument's dtype.
- **A2-c.** The counts come from raft's `contingencyMatrix` over the dense
  codes, into a K×K scratch whose k₁×k₂ block is copied out.
- **A2-d.** ARI and contingency refuse more than 46340 distinct labels in
  either argument, where raft's 32-bit index overflows; the 17 GB scratch at
  the bound is documented.
- **A2-e.** Two procedures, `silhouette-score` and `silhouette-samples`, on
  two shim entries.
- **A2-f.** The silhouette metrics are euclidean, sqeuclidean, manhattan,
  cosine and chebyshev, without Python's aliases; the rest of Python's table
  is a follow-up.
- **A2-g.** The tile keyword is `#:chunk-size`, like `#:batch-size` and
  `#:n-neighbors`.
- **A2-h.** Trustworthiness refuses float64. Silhouette and trustworthiness
  rows past a squared norm of 2¹²⁵ (float64 silhouette: 2¹⁰²¹), NaN and Inf
  among them, are refused.
- **A2-i.** `scripts/check-bindings.rkt` takes a family list,
  `'("cluster" "metrics")`, with one `<family>-bindings.rktd` each.
- **A2-j.** The family-neutral shim helpers (`support.hpp`, the index and
  norm bounds in `limits.hpp`, the row scans in `rows.hpp`/`rows.cu`) live in
  `shim/common`, and `deposit-for/who` in `cuml/core/private/deposit.rkt`;
  cluster is rewired with no behaviour change.
- **A2-k.** No hyperparameter tables and no estimators: the metrics are
  plain `define/who` procedures.

## Decisions recorded in leg A3 (#33)

- **A3-a.** `standard-scaler-result` holds mean, var, scale, n-samples,
  n-features, with-mean and with-std: sklearn keeps `mean_` under
  `with_mean=False`, and the column check needs n-features with both flags
  off.
- **A3-b.** The statistics come from raft's column-major
  `meanvar<double>` over a float64 column-major scratch, a chunk of columns
  at a time: the mean from one pass, the variance from a second over the
  centred scratch (one pass was 8.7e-7 off sklearn on a 1e-4 spread over
  1e6). Deterministic, and within about 1e-14 of sklearn. Raft's
  row-major `meanvar` is rejected: its last bits change from run to run and
  its float32 variances are up to 8.7e-4 off sklearn's (probes F14, F15).
  The owner accepted the two-pass variance in round 1.
- **A3-c.** The scratch is capped by the private parameter
  `current-scratch-elements`, default 2²⁶ (512 MiB); chunking changes no bit.
- **A3-d.** The statistics are float64 whatever X's dtype; the transforms
  round them to X's dtype. Integer and float16 X stay refused.
- **A3-e.** NaN and infinities are refused at fit, transform and inverse,
  with the location; sklearn ignores NaN at fit and passes it through at
  transform. The fit's entry says so.
- **A3-f.** A column gets scale 1 by sklearn's `_is_constant_feature` mask,
  var ≤ n·ε·var + (n·mean·ε)² in float64 (probes F7, F18), not only at an
  exact zero.
- **A3-g.** `gen:transformer` gains an optional `inverse-transform`, whose
  fallback raises `exn:fail:support`.
- **A3-h.** `define-estimator`'s `#:labels` is optional (no `gen:clusterer`
  without it), and it takes an `[inverse-transform proc]` entry.
- **A3-i.** `cumlrkt_family` takes `NO_LIBCUML`: `libcumlrkt_preprocessing.so`
  links `raftrkt::headers` only, and loading `cuml/preprocessing` maps no
  libcuml.
- **A3-j.** Sample weights are refused (`#:no-sample-weight`) pending a
  follow-up; raft has no weighted variance.
- **A3-k.** `standard-scaler-fit-transform` returns `(values result
  transformed)`; the generic `fit-transform` returns the matrix.
- **A3-l.** The guide's chapters scale with `standard-scaler-fit-transform`;
  `standardized` and `standardized-matrix` retire.
- **A3-m.** The census finds `preprocessing` from `cuml-preprocessing-lib`, as
  A2's derivation finds every family from its package.
- **A3-n.** L6 asserts both bounds (decided in round 1): with exact host
  moments and u = 2⁻²⁴ or 2⁻⁵³, |mean t − (x̄ − T(m))/T(s)| ≤ u checks the
  transform's arithmetic, |mean t| ≤ 4u·(|m|/s + 1) checks the mean statistic,
  and |sd t − 1| ≤ 4u. Fixed bounds were unreachable for |m|/s up to 1e5.
- **A3-o.** A scale that rounds to 0 in X's dtype gives non-finite output, as
  sklearn's does, and the inverse refuses it. The transform's entry says so.
- **A3-p.** The doc link check skips a struct field's name only inside that
  struct's definition box: each `boxed RBoxed` table skips the names of its
  own field declarations (`name :`), wherever the header renders them. Any
  unlinked use of the name outside that box, a bare identifier on a code-block
  line included, is still a finding.

## Decisions recorded in leg A4 (#47)

- **A4-a.** PCA is libcuml's `pcaFit`, `pcaTransform` and
  `pcaInverseTransform` on transposed column-major copies, with the shim's
  post-fit and scaling kernels; `libcumlrkt_decomposition.so` links libcuml.
  The copies also keep the caller's X intact, since the entries write to
  their input.
- **A4-b.** The results are in X's dtype; float32 is not widened.
- **A4-c.** cuML's column mean is not reproducible run to run, so there is
  no bitwise law for fits: transform and inverse of one result, and fits of
  exact-sum data, are bitwise; the rest is the twin's tolerances. The manual
  says two fits may differ in the last bits.
- **A4-d.** The shim applies sklearn's sign rule exactly: the first index of
  largest magnitude is made positive. cuML 26.08 already returns these signs
  on every input probed, ties included, so the kernel is a guard against an
  upstream change; a gtest pins it on hand-built components.
- **A4-e.** The shim fits min(n, d) components and reports sklearn's
  definitions: noise is the mean of λ[k:m], λ is clamped at 0, and the ratio
  is λ/Σλ[:m], 0 when the sum is 0.
- **A4-f.** `n-components` is in [1, min(n, d)]; `#f` means min(n, d).
- **A4-g.** Whitening is the shim's, never cuML's: the transform divides by
  max(√λ, ε) of the fit, the inverse multiplies by √λ.
- **A4-h.** Elements above √(max/(4·n·d)) are refused at fit, above
  max/(4·d) at transform, times min(1, minⱼ max(√λⱼ, ε)) when whitening, and
  above max/(4·k·max(1, √λmax)) (whitened) or max/(4·k) at inverse, before
  any allocation.
- **A4-i.** A matrix whose rows are all equal is refused.
- **A4-j.** One row or one column is refused.
- **A4-k.** The Jacobi defaults are `#:tol 0.0` and `#:iterations 15`; 0
  iterations are refused. The names stay `#:solver` and `#:iterations`; the
  twin maps `svd_solver` and `iterated_power`.
- **A4-l.** Transform and inverse refuse X in another dtype than the fit's.
- **A4-m.** `pcaFitTransform` is not bound: `pca-fit-transform` is fit,
  then transform, and returns `(values result matrix)`.
- **A4-n.** `pca-result` holds components, explained-variance,
  explained-variance-ratio, singular-values, mean, noise-variance,
  n-samples and whiten.
- **A4-o.** A3's finiteness scan moves into `shim/common` as
  `first_non_finite` and `require_finite`, beside the new element-magnitude
  and distinct-row scans; preprocessing calls the shared code.
- **A4-p.** `tol` crosses as `_double*`, so an exact real such as `0` or
  `-1` reaches the shim's check (the documented contract is `real?`).
- **A4-q.** Four laws were amended against measurements (disputes D1–D4):
  L4 allows 8·d·u for Jacobi (4·d·u full); Jacobi noise and ratio take the
  Jacobi λ bound 8·d·u·λ₁; the L14 transform bound adds ‖e_μ‖₂, the mean
  bound's norm, scaled as the whitened transform scales; and the component
  check skips components with λᵢ ≤ 64·u·λ₁, which span the null space.
- **A4-r.** X whose largest magnitude is below √(least normal)/ε (2⁻⁴⁰
  float32, 2⁻⁴⁵⁹ float64) is fitted as X·2ᵉ, its largest magnitude in
  [1, 2), in the transposed copy; components and ratio are kept, λ and noise
  scaled by 2⁻²ᵉ, σ and the mean by 2⁻ᵉ, so XᵀX no longer underflows
  (amended after A5 r0 finding 1). Other X has e = 0 and bitwise the same
  fit. `scale_exponent` in `shim/common` is shared with truncated SVD.

## Decisions recorded in leg A5 (#48)

- **A5-a.** Truncated SVD is libcuml's `tsvdFitTransform`, `tsvdTransform`
  and `tsvdInverseTransform` on transposed column-major copies, with the
  shim's post-fit kernel; transform and inverse of one result are bitwise
  equal to cuML-Python's, and `tsvd-fit-transform`'s matrix is bitwise
  `tsvd-transform` of the same X.
- **A5-b.** The signs are A4-d's rule, from the shared kernel in
  `shim/decomposition/src/signs.cuh`; the fit-transform matrix negates the
  columns the rule flips.
- **A5-c.** `#:n-components` defaults to 1, cuML's.
- **A5-d.** `#:tol` defaults to 0.0 and `#:iterations` to 15, as in A4-k;
  cuML-Python's tol of 1e-7 is the one parameter the twin maps differently.
- **A5-e.** `n-components` is in [1, min(n, d)], with A4's message form.
- **A5-f.** NaN and negative-zero singular values are reported as +0.
- **A5-g.** The explained-variance ratio is +0 when the total variance is
  0; a matrix whose rows all equal the first reports +0 variances and
  ratios, since raft's mean leaves rounding noise there.
- **A5-h.** A squared Frobenius norm above 2¹²⁵ (float32) or 2¹⁰²¹
  (float64) is refused before any allocation.
- **A5-i.** Transform and inverse refuse X in another dtype than the fit's,
  as A4-l.
- **A5-j.** Rows are at most 2³¹−1 and columns at most 46340, so the d×d
  Gram matrix fits the solver's `int`, with A4's messages.
- **A5-k.** The explained variance is cuML's and sklearn's: the population
  variance of each column of the transform, the ratio over the sum of the
  columns' population variances of X.
- **A5-l.** One row or one column is refused, as A4-j; a constant matrix is
  accepted (unlike A4-i), since truncated SVD does not centre.
- **A5-m.** `tol` crosses as `_double*`, as A4-p.
- **A5-n.** X whose largest magnitude is below √(least normal)/ε is fitted
  as X·2ᵉ in the transposed copy, A4-r's `scale_exponent`; σ is scaled back
  by 2⁻ᵉ and the explained variance by 2⁻²ᵉ, components and ratio kept
  (amended after A5 r0 finding 1). The fit-transform matrix is then
  `tsvdTransform` of the unscaled X, so it keeps A5-a's bitwise equality
  with `tsvd-transform` (amended after A5 r1 finding 1). Other X has e = 0
  and bitwise the same fit, so L18 is unchanged.
- **A5-o.** Transform and inverse refuse an X element of magnitude above
  max/(4·d) and max/(4·k), A4's bound without the whitening factor
  (amended after A5 r0 finding 2).

## Decisions recorded in leg A6 (#49)

- **A6-a.** The Decomposition chapter runs on wine, as #49 says; digits waits
  for bkc39/datasets#10 and the embeddings chapter (B4).
- **A6-b.** `crosstab` and `agreement` are retired from the helpers and from
  all five chapters that printed them, with `guide-docs-test` and the
  `check-doc-links` self-test.
- **A6-c.** A table is `counts-of` (a guide helper over `contingency-matrix`)
  of the class ids against the device labels: rows the classes in order of
  first appearance, columns the clusters in the run's numbering. The tests pin
  its columns as a sorted multiset (`cluster-columns`), so a renumbering moves
  no pin.
- **A6-d.** A score is `(rounded (adjusted-rand-score ids labels))`, a string
  from the guide helper `rounded`; each is pinned against the exact rational
  ARI of its pinned table (`table-ari`). `class-ids`, `counts-of`, `rounded`,
  `leading`, `cumulative`, `components-for`, `columns-of` and `spectrum` live
  in `guide/helpers.rkt` once, and the tests import them (amended after A6 r0
  style items 1, 2, 4, 5 and 13, and A6 final style item 2).
- **A6-e.** No reconstruction section until `mean-squared-error` is bound.
- **A6-f.** float32, the guide's default. The k-means labels on the two
  components hold by a margin: every sample's nearest and second-nearest
  centroids differ by at least 0.071 (whitened 0.126), the bounds
  `guide-decomposition-test` checks.
- **A6-g.** The decomposition values are oracle-checked by an sklearn twin
  (`guide-twin-test`, `python/guide_twin.py`) on the device's float32 rows.
  The ratios sit at least 10 parity bounds (A4 L14's 64·u·λ₁ over Σλ) from a
  rounding boundary at 3 places; the singular values only 8.4 and 3.3
  bounds (σ's bound derived from L14's λ bound), so the twin asserts one
  bound for them, plus G4's 64·u·σ₁ for truncated SVD's.
- **A6-h.** Whitening is in the k-means comparison. Two components cluster
  about as well as the 13 columns (ARI 0.895 against 0.897) and whitened
  better (0.912), as in sklearn's example (0.896 / 0.912). The two clusterings
  are not the same partition (ARI 0.946 between them); no prose claims they
  are. Corrected after A6 r0 finding 1: the earlier "0.912 against 0.864, the
  same clusters" held only for seed 0 with one init.
- **A6-i.** `ex-decomposition` is the last Examples chapter, after HDBSCAN,
  so wine is introduced in `ex-kmeans` first.
- **A6-j.** Every k-means fit in the Decomposition chapter, the figure's
  included, takes `#:n-init 10`, and the tests evaluate the chapter's own
  examples, in order, in a sandbox, and pin the printed scores (amended after
  A6 r2 finding 1). Over seeds 0 to 99 the ARI ordering (whitened at least
  both others) holds for 99 seeds and fails at seed 73; in misplaced wines it
  holds for all 100: whitened misplaces no more wines than either other
  clustering, and two components are within one wine of the 13 columns.
  `guide-decomposition-test` checks the wine counts over seeds 0 to 9 and
  73. The other chapters' k-means comparisons hold for every k-means seed 0
  to 9 with one init and stay as they are.

## Decisions recorded in leg B1 (#50)

- **B1-a.** `define-estimator` gains `#:supervised`: the generic `fit`
  passes `y` as `#:y`. Existing estimators expand unchanged.
- **B1-b.** `fit-transform` and `umap-fit-transform` return the fit's own
  embedding (`#:fit-transform umap-result-embedding`), `eq?` to the
  result's, not fit then transform.
- **B1-c.** `random-state` defaults to 0; `#f` is Python's None, a drawn
  seed.
- **B1-d.** `#:a` and `#:b` are exposed; giving only one is refused.
- **B1-e.** a and b are fitted in Racket (`curve.rkt`, Levenberg–Marquardt
  in normalised coordinates), within 2.65e-6 relative of scipy's
  `curve_fit` on the 47 probed pairs; the header takes them, and
  learning-rate, as `double` by value (`_double*`).
- **B1-f.** n-neighbors above the row count is clamped to it, as Python
  does.
- **B1-g.** Transform refuses an n-epochs below 3 (P5: upstream reads an
  empty edge list).
- **B1-h.** nn-descent below 150 rows is refused (P7: non-finite at 10, 30
  and 60 rows).
- **B1-i.** A non-finite scan after fit and transform refuses a diverged
  optimisation and frees the output; the message prints the value (inf or
  nan, P10).
- **B1-j.** Metrics are euclidean, sqeuclidean, manhattan, chebyshev and
  cosine; nn-descent refuses manhattan and chebyshev.
- **B1-k.** X is float32 only.
- **B1-l.** y is int32 or int64, −1 for unlabelled, sent as dense float32
  codes, so labels past 2²⁴ stay distinct (P12).
- **B1-m.** No umap-learn twin in this leg: the oracles are Python cuML
  (bitwise, brute force), the measured floors and scipy for the curve.
- **B1-n.** `graph_` is not exposed.
- **B1-o.** The §8 upstream parameters are fixed, not keywords.
- **B1-p.** The logger level is `warn`.
- **B1-q.** A2's dense-label kernel and the normless-row scan move to
  `shim/common`; metrics and manifold call the shared code.
- **B1-r.** Brute-force fits and transforms are bitwise repeatable in and
  across processes for both inits (P1, branch D); nn-descent is not (P3)
  and is documented so. Transforms of rows whose neighbour distances tie
  (digits) are not, here or in Python cuML; documented, and L6 checks the
  digits transform on jittered rows (amended after B1 r0 finding 4).
- **B1-s.** The f22 magnitude refusal uses the common double-sum scan, so
  1e19 rows are refused although Python fits them (P8): a conservative
  departure.
- **B1-t.** The facade re-exports the private module minus the `/who`
  forms (A4's pattern), not an `only-in` list.
- **B1-u.** Given a and b are refused below 2⁻¹²⁶ on the value passed
  (R5), so a subnormal or underflowing value never reaches the shim's f11
  (B1 r0 finding 6).
- **B1-v.** A learning-rate whose float32 rounding is below 2⁻¹²⁶ is
  refused at fit and transform (f9), where cuML would run with a zero step
  (B1 r0 finding 7).
- **B1-w.** Transform scans the result's training X as fit scans X (finite,
  magnitude, cosine zero rows) before scanning the new X, at O(nd), since
  `umap-result` is exported and the X is kept by reference (B1 r0
  finding 8).
- **B1-x.** Spectral init is refused unless n ≥ 2(n-components + 2) (f26,
  fit only; transform never runs the spectral solve). cuVS's spectral
  embedding sizes its Lanczos basis at ncv = min(n − nev, max(2·nev + 1, 20))
  with nev = n-components + 1, and raft's `lanczos_smallest` writes row
  nev + 1 of that basis (`lanczos.cuh:678-679`), so it needs ncv ≥ nev + 2.
  Python cuML 26.08, 10-column blobs, with exit status: n = 2·nev
  (6/2, 8/3, 40/19, 98/48, 400/199, 798/398, 800/399) segfaults plain (139)
  and under memcheck either reports 86 to 144 errors (6/2, 8/3, 40/19,
  98/48, 798/398) or dies with SIGSEGV (exit 11) after printing "ERROR
  SUMMARY: 0 errors" (400/199, 800/399); n = 2·nev + 1 (7/2, 9/3, 41/19,
  99/48, 401/199, 799/398) segfaults plain (139) and dies with SIGSEGV under
  memcheck (exit 11) after printing "0 errors"; n = 2·nev + 2 and
  2·nev + 3 (8/2, 9/2, 10/3, 11/3, 42/19, 43/19, 100/48, 101/48, 402/199,
  800/398) exit 0 with 0 errors. Supervised fits match: 7/2, 9/3, 99/48
  crash, 8/2, 10/3, 100/48 are clean. Under a pooled allocator the stray
  accesses land in neighbouring memory, which is where B1 r0's
  non-repeatable 600-component transforms and the later
  `cudaErrorIllegalAddress` came from. Refused rather than documented: the
  region is memory-unsafe or crashes the process (amended after B1 r0
  fault; the r0 bound n > 2(n-components + 1) let n = 2·nev + 1 through,
  corrected after B1 r1 finding 1). Spectral init also refuses an n·ncv
  basis past 2³¹ − 1 elements through the shared `require_basis` (f27,
  B1 r1 finding 2).

## Decisions recorded in leg B2 (#51)

- **B2-a.** `#:method` takes `'fft` and `'exact` only; Barnes-Hut is not
  exposed (it spins forever once coordinates go non-finite).
- **B2-b.** `min_grad_norm` is 0 for `'fft` and 1e-7 for `'exact`, with no
  keyword. cuML's FFT early stop reads mean |x-step|/2 from iteration 0
  and collapses the embedding on 12000 rows at learning rate 200; L8 pins
  Python's collapse beside our full run.
- **B2-c.** learning-rate defaults to 200 with cuML's "none" rule (r
  before the exaggeration ends, 2r after); `'auto` is not offered.
- **B2-d.** `#:n-neighbors` defaults to `#f`, meaning
  min(1023, max(2, ⌈3·perplexity⌉)), clamped to the row count; above
  1023 is refused (f6).
- **B2-e.** perplexity is refused at or below 1 in float32 (f7, whose
  message says "in float32") and above min(n-neighbors, n) (f17).
- **B2-f.** `define-estimator` gains a `[fit-transform proc]` entry: the
  estimator is `transformer?`, its `fit-transform` is `proc` of the fit's
  model, and its `transform` raises "transform: tsne has no transform; use
  fit-transform". It cannot be combined with `[transform ...]` (a syntax
  error). Existing estimators expand unchanged.
- **B2-g.** distances are squared (`square_distances` true), as Python's
  default.
- **B2-h.** n-components is kept and accepts only 2 (f4).
- **B2-i.** the keyword is `#:max-iter`; `n-iter` is the result field.
- **B2-j.** `tsne-fit` returns a `tsne-result` (embedding, kl-divergence,
  n-iter, params). `tsne-fit-transform` returns `(values result
  embedding)`, as every other `X-fit-transform` (A3-k, B1-b), not the
  matrix alone as the spec proposed.
- **B2-k.** a kNN of all-zero distances without every row equal is caught
  by f23 after the fit.
- **B2-l.** a `#f` random-state draws the seed in Racket, so FFT is always
  reproducible under `(random-seed k)`; P4 measured the deterministic FFT
  path at 1.3–1.9× the time of `random_state=None`.
- **B2-m.** f23's message has B1's shape, with the advice of B2-x.
- **B2-n.** KL divergence and the iteration count come back as host
  out-parameters of the job (PCA's shape), not deposit regions. cuML
  computes KL at iteration max_iter − 1 before its break check and returns
  the last iteration's index, so n-iter = min(iter + 1, max-iter) and
  kl-divergence is `#f` unless n-iter = max-iter.
- **B2-o.** `to_columns` and `to_rows` moved to `shim/common`
  (`transpose.{hpp,cu}`, `device.cuh`), UMAP's scans to
  `manifold_support.{hpp,cpp}`; PCA, tSVD and UMAP results are bitwise
  unchanged. `bound-params`, `drawn-seed`, `finite-real?` and
  `metric-code` moved to `cuml/manifold/private/support.rkt`.
- **B2-p.** random-state is checked in the shim ("random-state: expected
  at least 0, got -1"); the job takes it as `_int64`.
- **B2-q.** L3 runs the small sweep at perplexity min(30, n), since f17
  refuses the default perplexity below 30 rows.
- **B2-r.** The manual's example runs at perplexity 5: on its 60 rows FFT
  at perplexity 10 ends at KL 5.41 and ARI 0.09 (2 and 3 are as bad,
  20 gives 0.75 with min-cluster-size 5), where exact gives 1.0 at every
  perplexity from 2 to 20.
- **B2-s.** `tsne-sklearn-digits-twin-test` takes 55 s (sklearn's exact
  t-SNE on digits, CPU-bound) and has a 180 s entry in `info.rkt`.
- **B2-t.** Under `'sqeuclidean` a row's squared norm is at most 2⁶¹
  (f20b). cuML squares the kNN distances, a
  fourth power under sqeuclidean; opposite rows give a squared distance
  of 4·|a|², at most 2⁶³ here, so its square stays at or below 2¹²⁶,
  a factor of 4 under float32's maximum, whatever the rounding of
  |a|²+|b|²−2a·b in float32. Two-column rows inside 2⁶²−2³⁸ whose float32
  norm rounds to 2⁶² diverge under both methods: (1807712000, 1159251072)
  and 7 other directions. Measured at 2⁶¹ on
  `tiny`-shaped opposite rows, both methods, all finite: those 8
  directions rescaled to just inside 2⁶¹ (16 fits), and 24 random two-
  and 24 random three-column directions at the limit, 37 of them with a
  float32 norm that rounds to 2⁶¹ (96 fits).
- **B2-u.** L6's bounds are measured, not Python's seed spread or
  upstream's digits-derived 0.05. Exact: 40 fits
  per fixture, trustworthiness at k = 10, floor = min − (max − min):
  blobs 0.97176–0.97447 (floor 0.969), overlap 0.86713–0.88865 (0.845),
  digits 0.99048–0.99208 (0.9888). Against sklearn (blobs 0.97687,
  overlap 0.91393, digits 0.99237), bound = largest |ours − sklearn| +
  (max − min): blobs 0.00512 → 0.008, overlap 0.04680 → 0.07, digits
  0.00189 → 0.004. FFT seed 0 is bitwise Python's (L5), so a check
  against Python's spread cannot fail; it gets an absolute floor, Python's
  20-seed min − δ: blobs 0.96900 − 0.00369 → 0.965, overlap
  0.84700 − 0.02085 → 0.826, digits 0.98827 − 0.00238 → 0.9858 (ours
  0.97011, 0.85080, 0.98857). The blobs and overlap quality tests do not
  call Python, and their names carry no `twin`.
- **B2-v.** Under `'pca` init the rows' squared distances from their mean,
  summed in double, are at most 2¹²⁶ (f20d). cuML rescales the PCA
  projection by its standard deviation, whose float32 sum of y² over all
  rows is bounded by that total; past float32's maximum it is inf and Y/inf
  is 0, so exact returns an all-zero embedding without error and FFT
  diverges, at any learning rate. The failure tracks the total, not the
  row count: 16 rows at 2.56·10³⁸ and 40 rows at 1.6·10³⁸ fit, 16 rows at
  4·10³⁸, 40 at 3.6·10³⁸ and 4000 at about 4·10³⁸ do not. 2¹²⁶ leaves a
  factor of 4, as f20b does. After the fit an embedding whose rows all
  equal row 0 is refused ("the embedding is constant, use init 'random");
  with f20d in place no input reaches it, so the gtest covers
  `require_unlike_first` and not this call.
- **B2-w.** Under `'manhattan` a row's L1 norm, summed in double, is at
  most 2^62.5 (f20c). cuML squares the kNN distances, so opposite rows give
  a squared L1 distance of at most 4·2¹²⁵ = 2¹²⁷. f20 does not cover it:
  (3.5·10¹⁸)×3 has a squared norm inside 2¹²⁵ and a squared L1 distance
  of 4.41·10³⁸. The bound keeps a factor of 2, so (3·10¹⁸)×3, which cuML
  fits, is refused; rows ±v×3 at the largest float32 v with 3v ≤ 2^62.5
  fit under both methods. Under `'euclidean` and `'chebyshev` the squared distance
  is at most 4·2¹²⁵ under f20 already, so they need no bound of their
  own; f20b and f20c are the two metrics where it is larger.
- **B2-x.** f23's advice is "lower learning-rate, centre or rescale X, or
  raise n-neighbors". cuML multiplies the squared kNN distances by the
  reciprocal of their largest. That is inf in float32 once the largest
  neighbour distance under the metric is below 2⁻⁶⁴ (about 5·10⁻²⁰), and
  0·inf is NaN once every computed distance is 0. Three inputs reach it:
  rows whose largest neighbour distance is below 2⁻⁶⁴; rows far from the
  origin, whose ‖x‖²+‖y‖²−2x·y cancels to 0 in float32 under `'euclidean`
  and `'sqeuclidean` (a 1.7·10⁹ time column, which fits centred); and
  duplicate rows that fill every row's neighbourhood (40×(0,0) and
  40×(1,1) at perplexity 5, which fit at n-neighbors 60; at 1023 or more
  copies of every row no n-neighbors fits, so X is deduplicated). No pre-fit check
  catches them. The shim does not centre X: that would break bitwise parity
  with Python cuML.

## Decisions recorded in leg B3 (#27)

- **B3-a.** Spectral embedding lives in `cuml/manifold` over
  `ML::SpectralEmbedding::transform`; `spectral-clustering-result` stays one
  field.
- **B3-b.** The procedures are `spectral-embedding-fit`, `-fit-graph`,
  `-fit-transform`, `-params` and the `spectral-embedding-result` struct;
  the estimator is `spectral-embedding`, whose `fit-transform` is the
  one-call form and whose `transform` raises.
- **B3-c.** Dense X takes a fixed `'nearest-neighbors` affinity (s0 refuses
  any other in `#:params`); a COO graph goes through `-fit-graph`. No
  `'rbf`, dense precomputed or precomputed-nearest-neighbors input (#28).
- **B3-d.** `#:n-neighbors #f` means min(256, max(2, ⌊n/10⌋)); the result
  records the count used and the params keep `#f`. Counts above 256 are
  accepted and documented as not repeatable.
- **B3-e.** The shim applies sklearn's sign rule: each column's first entry
  of largest magnitude is positive (`make_largest_positive`). The Python twin
  applies the same rule to cuML's output.
- **B3-f.** `#:norm-laplacian` and `#:drop-first` are keywords, both `#t`
  by default, shared with the estimator.
- **B3-g.** n-components defaults to 2.
- **B3-h.** X whose largest magnitude is below 2⁻⁴⁰ is embedded as an exact
  power-of-two-scaled copy, so the embedding is bitwise scale-invariant
  (L7).
- **B3-i.** Squared row norms past 2¹²⁵ are refused (s11).
- **B3-j.** After the solve, a non-finite entry (s13, gtest only) and an
  all-zero column (s14) are refused with the outputs freed.
- **B3-k.** Self-loops in a given graph are refused (g5), as leg 5 does.
- **B3-l.** A graph that is not symmetric is used as given and documented. A
  graph fit refused for an inaccurate or NaN eigenvector names the asymmetry
  in place of B3-v's advice; a zero column keeps B3-v's advice; cuML's failure
  to converge passes through as cuML raises it.
- **B3-m.** Disconnected graphs are not refused (L11). A graph whose
  Laplacian repeats eigenvalues (rings, grids, complete graphs, stars,
  identical pieces) can give a wrong embedding or a zero column, with either
  Laplacian, on both paths. The graph path refuses what B3-y detects; the
  dense path cannot check, and L11 pins its departure on two identical
  polygons. Neither the refusals nor the manual offer a remedy.
- **B3-n.** `#:random-state #f` draws its seed in Racket.
- **B3-o.** n-neighbors above the row count is refused (s9).
- **B3-p.** X needs at least 2 columns (s5).
- **B3-q.** A given graph keeps leg 5's bound: entries plus samples at most
  2³¹−1 (g3).
- **B3-r.** Leg 5's graph checks live in `shim/common/graph.{hpp,cu}`, the
  2(nev + 1) Lanczos bound in `require_lanczos_rows`, and the sign rule on a
  row-major matrix in `shim/common/largest_positive.{hpp,cu}`. PCA's sign
  kernel, which writes a transposed output, lives in
  `shim/decomposition/src/signs.cuh`.
- **B3-s.** Spectral clustering's result carries labels only; its
  embedding comes from `spectral-embedding-fit-graph`.
- **B3-t.** X is not centred; the manual says to centre X far from the
  origin.
- **B3-u.** The eigensolver's tolerance (1e-5) is not exposed. Without
  norm-laplacian, weights spanning orders of magnitude can give a wrong
  embedding or a zero column that B3-y does not see; the manual says to use
  norm-laplacian for such graphs, and the refusal advises it (B3-v).
- **B3-v.** Racket resolves n-neighbors and passes the count to the shim,
  which returns only the embedding. A refusal after the solve names the likely
  cause: on the dense path, duplicated or uncentred X or n-neighbors; on the
  graph path, graphs whose Laplacian repeats eigenvalues; plus samples without
  edges, with norm-laplacian when there are at least as many as eigenvectors
  asked for and without it when there is any; plus norm-laplacian when,
  without it, the summed weights span 2⁸ or more; for an inaccurate or NaN
  eigenvector of a graph that is not symmetric, only that.
- **B3-w.** B3's tests split per seam: L1-L3 and L7-L12 in `-law-test`, L4
  in `-determinism-test`, L5-L7's twins in `-twin-test`, and L13 in
  `-refusal-test` (dense X), `-graph-refusal-test` (the graph's shape) and
  `-eigen-refusal-test` (the eigensolver's refusals).
- **B3-x.** Without norm-laplacian, a given graph is embedded as an exact
  power-of-two-scaled copy whose largest summed weight is in [1, 2), so the
  embedding is bitwise invariant to the scale of the weights; with it, the
  embedding scales as 1/√s on its own.
- **B3-y.** After a graph fit, the shim refuses a column whose eigen-residual,
  over the largest degree (the normalised Laplacian's with norm-laplacian), is
  above 10⁻³ or NaN, and with drop-first a constant column. A fit displaced by
  samples without edges can be returned without an error.
- **B3-z.** Duplicate entries of a given graph add: the shim sums them on
  the device in double before the solve and rounds once, so a graph split into
  duplicates embeds bitwise as its sum. Python cuML sums them in float32 in no
  fixed order, so three or more duplicates of one entry can differ by an ulp.
  Each entry, before adding, is 0 or at least the smallest normal float32.

## Decisions recorded in leg B4 (#52)

- **B4-a.** The guide's palette has 10 label ids, 0 to 9: tab10's brown
  `#8c564b` and cyan `#17becf` join as ids 8 and 9, with the markers
  `triangleleft` and `6star`.
- **B4-b.** HDBSCAN in the Embeddings chapter takes `#:min-cluster-size 60
  #:min-samples 10`.
- **B4-c.** UMAP and t-SNE run at their defaults.
- **B4-d.** Spectral embedding is not in the chapter.
- **B4-e.** The trustworthiness line prints PCA's two components beside
  UMAP and t-SNE.
- **B4-f.** cuml-doc and cuml-test depend on the `datasets` umbrella, one
  dependency for the guide's data (`data_only` in `pkg-deps.sh`), with
  `datasets-core` at 0.2; digits comes from its UCI part. The dev shell's
  home is keyed on the datasets pin as well as rkt-raft's and the tools'.
- **B4-g.** Every printed value is pinned exactly. UMAP's, t-SNE's and
  HDBSCAN's values are checked against Python cuML's twin, and PCA's
  trustworthiness over 10 fits; seeds 0 to 9 are floors for the prose's
  comparisons.
- **B4-h.** `ex-embeddings` is the last Examples chapter, so digits is
  introduced last.
- **B4-i.** t-SNE's figure has an HDBSCAN panel beside the digit panel.
- **B4-j.** Repeatability is checked in one process; across processes it is
  B1 L6's and B2 L4's on digits.
- **B4-k.** `scored` is a guide helper in `guide/helpers.rkt`.

## Decisions recorded in leg L0 (#86)

- **L0-a.** `r2-score`, `mean-squared-error` and `accuracy-score` are the
  shim's own reductions (`shim/metrics/src/scores.cpp`, `scores_device.cu`):
  one deterministic thrust/CUB tree per sum, accumulated in double, with
  power-of-two prescaling. cuML's `r2_score_py` and `accuracy_score_py` are
  not called.
- **L0-b.** On a `y-true` that is constant over the samples of positive
  weight (exact equality with the first), r2 is 1.0 when `y-pred` equals it
  there and 0.0 otherwise, n = 1 included.
- **L0-c.** `#:sample-weight` on all three; matrix input to
  `mean-squared-error` with the uniform average over columns only.
  `multioutput`, `force_finite`, `normalize` and `squared` are not bound.
- **L0-d.** Mixed float32/float64 arguments are accepted, as the labels
  accept int32 with int64.
- **L0-e.** Negative weights are refused.
- **L0-f.** No magnitude refusal. Every scaling is by a power of two, so r2
  is exactly scale-invariant and the error is `+inf.0` only past the flonum
  range. Weights are divided by 2^e_w, e_w = ilogb(max w); a sample is
  positive when its scaled weight is (a weight at most 2^(e_w − 1075)
  counts as zero), and a weight w below 2^(e_w − 1022) is held as a
  subnormal multiple of 2^(e_w − 1074), a relative error of up to
  2^(e_w − 1075)/w in that weight. Over the positive samples only, with
  e = ilogb(max |y|, |ŷ|): r2 divides the values by 2^e, so that its
  weighted mean ȳ cannot overflow; MSE divides them by 2^e_s,
  e_s = max(0, e − 1021), only as far as the difference needs, so every
  residual of values below 2^1022 is the correctly rounded y − ŷ. With s
  that value scaling, each residual s·y − s·ŷ is divided again by 2^e_r,
  e_r = ilogb(max |s·y − s·ŷ|), and for r2 each deviation by 2^e_d before
  squaring. The deviation is anchored at the first positive-weight sample
  f, (s·y − s·y_f) − m, m the weighted mean of s·y − s·y_f, so a heavy
  near-constant sample's rounded mean cannot swamp a light sample's spread
  (#98: y ≈ 2.59e-113 at weights 2.7e232 and 2.5e173 scored 1.0 against
  the exact −178637.99, as sklearn does; now 0.75 ulp off, inside the
  pinned 2-ulp bound, `anchored-r2-ulps`);
  e_d = ilogb(max |(s·y − s·y_f) − m|); both maxima are over
  the positive samples, whatever their weights. The final ratio divides
  the frexp mantissas and applies one ldexp, so it is rounded once, as a
  normal number, whatever the exponents: with R′ = m_R·2^a,
  D′ = m_D·2^b and d·W′ = m_W·2^c, MSE = ldexp(m_R/m_W,
  a − c + 2(e_s + e_r)) and r2 = 1 − ldexp(m_R/m_D, a − b + 2(e_r − e_d)).
  All-zero residuals give R′ = 0, so exactly 1.0 and 0.0. D′ can be 0
  while y-true varies, when the 2^e scaling flushes every y-true to zero
  (y-true 2^-60 and 2^-59 beside ŷ 2^1023); r2 is then −inf.0, which is
  the rounded score.
  Zero-weight samples never enter a maximum or a sum, so a large value
  behind a zero weight changes nothing. In r2 a residual more than 2^1022
  below the largest |y|, |ŷ| is rounded on the subnormal grid of the 2^e
  scaling; MSE keeps its bits. A light weight costs precision in two
  places. Its own term w′·r′² carries the weight's relative error. And
  since e_r (or e_d) ignores the weights, when a light sample holds the
  largest residual (or deviation), every other sample's scaled residual
  r′ is below 1, and the term w′·r′² of any sample whose r′² falls below
  2^-1022 (a residual more than 2^511 below the largest) is rounded on the
  subnormal grid, an absolute error of up to 2^-1075 per term, normal
  weights included. Those terms carry the score when the light sample's
  own term is small, so it is accurate only to about n·2^-1075 against
  their sum.
- **L0-g.** The Decomposition chapter gains its Reconstruction section.

## Decisions recorded in leg L1 (#87)

- **L1-a.** The family is package `cuml-linear-model-lib`, collection
  `cuml/linear-model` and native name `linear_model`: one `-`→`_` rule in
  `install-native.rkt`, `native.rkt`, `scripts/check-bindings.rkt`,
  `flake.nix` and the CMake family name.
- **L1-c.** Every column, y and the weights are scaled by powers of two before
  olsFit and the results scaled back (`shim/linear_model/src/glm_staging.cpp`,
  kernels in `glm_staging_device.cu`). Zero-weight rows are left out of the
  staged copy (when at least two rows have positive weight), on the solve
  and on the nothing-to-solve path, so a zero weight is a deleted row
  bitwise. The weights are staged first, divided by 4^k,
  the least power of 4 at or above 2^ilogb(max w); a row counts as
  positive when its staged weight is: a weight at most 2^−150·4^k (float32)
  or 2^−1075·4^k (float64) counts as zero. In float64 this is L0-f's
  cutoff; in float32 it is not (r2-score stages float32 weights in double),
  so the estimator's `score` can count a row its `fit` dropped, as the
  Scribble says. The positive-row count
  m and the wide rule, compaction, the constancy and nothing-to-solve checks,
  the exponents and the residual check all read the staged weights.
- **L1-c, exponents.** Column j's power of two is −ilogb of its weighted
  spread over the positive rows: √Σw(x−x̄)² with fit-intercept, √Σw·x²
  without. It is computed in double on the column divided by the power of
  two of its largest |x|, falls back to that power when the sum underflows,
  and is capped so that n times the staged max |x| times the staged max
  weight (under 2) stays finite (review r3 L1). The mean's Σw·x is summed in
  the pass that finds the largest |x|, carried as a significand and a power
  of two, so it needs no largest first. The spread, and the mean and
  weight total that feed it, are summed over the compacted positive rows one
  column at a time, in a tree fixed by the row count alone, so a zero weight
  is bitwise a deleted row (T6) and no other column, nor a column's position,
  changes them (E4); round 2's one reduce_by_key over all n·d entries let
  either move a spread within an ulp of a power of two across it (review r3
  M1). Every such sum, the target's and the residual check's included, goes
  through one chunked-fold kernel (`chunk_totals` in `glm_device.cuh`):
  2048-row chunks, each folded in a fixed tree over a 256-thread block with
  a column count the caller fixes, never chosen from d, then the chunk totals
  folded in a fixed tree; a single vector is the one-column case (review
  final C-1). y takes the
  power of its largest |y|. Rounds 0 to 2 took every column's from its
  largest |x|: a column with a large mean against its spread, or one whose
  variation sits on low-weight rows, then had a centred, weighted Gram
  eigenvalue under raft's absolute 1e-10 eps, and eig dropped its direction
  (review r2 H1, H2). One power of two per column, so E1 holds on non-wide
  fits: scaling a column by 2^k scales its coefficient by 2^−k exactly.
- **L1-c, against other libraries.** Python cuML does not scale, so a float32
  column at 1e-5, a float32 y at 1e37 and a constant column under qr give it
  wrong or NaN coefficients; scikit-learn returns the minimum-norm solution
  for collinear columns, where this fit can refuse (L1-e). With weights and
  an intercept, fits above a few thousand rows can differ in the last bits
  between runs, as in Python cuML. These were in the Scribble entry until
  the final style read (R10) cut it to what the fit does and refuses; the
  entry keeps the run-to-run disclosure.
- **L1-c, wide rule (V1).** With m positive-weight rows, a fit is wide when the
  kept columns d' exceed m − 1 with an intercept, or m without one. A wide fit
  stages every kept column with one shared exponent (the least of the kept
  columns' exponents, that of the widest spread) and solves with the Jacobi SVD whatever the algorithm, so the staged
  problem is a uniform rescaling of the original and the SVD's minimum-norm
  solution is scikit-learn's. In float32 with an intercept the SVD does not
  reach the minimum-norm solution on every wide X: it interpolates y but can
  differ from it by order 1 (spec F6); float64 reaches it to rounding.
  Bitwise parity with raw Python cuML holds only on already-staged data (E8);
  the staged recipe is bitwise (P1).
- **L1-d.** Columns constant over the positive-weight rows (zero, without an
  intercept) are dropped and get coefficient 0; with nothing left to solve, or
  a constant y, olsFit is not called.
- **L1-e.** A fit whose residual cosine on the staged data (the centred,
  weighted cosine between each kept staged column and the residual
  r = (y − ȳ) − Σ(v − v̄)·c, uncentred without fit-intercept, over the
  compacted positive-weight rows, in each column's staged units, since its
  power of two cancels in its cosine; v̄ is the planner's mean rounded to a
  double, less the remainder ρ = Σw(v − v̄)/Σw that the spread pass sums
  alongside the spread (and target_centre for y), so the centring carries
  ρ's rounding error rather than v̄'s: without ρ, a float64 column at
  10¹³ + U(0, 1) kept an error Σw·ε·(v − v̄) that read as a cosine of
  2.5·10⁻⁵ and refused a sound fit (review r4 M1); each of
  Σw·c², Σw·c·r and Σw(y − ȳ)² is carried as a significand and a power of two
  rescaled at each addition, so no product underflows or overflows double)
  exceeds
  2⁻⁸ (float32) or 2⁻¹⁸ (float64) is refused (V13). A kept column whose staged
  values are 0 on every positive-weight row (the shared exponent of a wide fit
  underflowed it) is skipped: it cannot correlate with the residual, and its
  coefficient is 0; any other column whose cosine is not finite is refused. The check
  does not see the intercept: centring removes any constant error, so Σ w r = 0
  is left to cuML's closed form ȳ − x̄ᵀc. A check of |Σ w r| against
  √(Σ w)·‖ỹ_c‖ was not added because it refuses sound float32 fits whose y mean
  dwarfs its spread (y = 10⁶ + N(0, 1): rounding alone gives about 6·10⁻²).
  Law T4 tests Σ w r = 0. The bound is on that cosine, not on the
  coefficients: a coefficient fixed only by rows of low weight w carries an
  error of about u·√(w_max/w) under every algorithm (normwise backward
  stable, within T1's κ̃ of the staged X), and eig ('auto) can lose it
  entirely once w/w_max is below about u²; the wrong fit's residual is then at
  rounding level, so the check cannot see it (review r3 M2).
- **L1-e, the T laws' coordinates (L3r, #111).** Every fit solves the
  staged problem: the weights times 2^(even_floor(−⌊log₂ max w⌋)) (the
  shim's `prepare_fit`, so 1/4 for the seeded weights 1 to 4); column j
  times D_j = 2^(−⌊log₂ s_j⌋), s_j² = G_jj the weighted (centred with an
  intercept) Gram's diagonal on those weights, the spread `plan_staging`
  measures; one shared D_j = min over the kept columns for a wide fit
  (L1-c); y times 2^(−⌊log₂ max|y|⌋) over the positive-weight rows. The
  staged coefficients are c̃ = 2^(e_y)·D⁻¹c, the problem's condition is
  κ̃ = κ(G̃)^½ over the kept columns of G̃ = DGD, and `staging-of` computes
  the weights' power, D, 2^(e_y), κ̃ and λ̲, the outer bracket's lower end
  of λ_min(G̃), exactly from the rationals (`spread_exponent`'s overflow
  cap binds only for a spread below 2^(−reach) of the column's largest,
  which a kept dtype column cannot have; a spread within ulps of a power of
  two can stage one column a factor 2 off the host's D, which moves κ̃ by at
  most 2). The weights' power of four moves every e_j by the same integer,
  so κ̃ does not see it; D and c̃ do, and with them T1's
  max(max|c̃*| + C1, 1).
  The laws are the earlier ones restated there, plus the centring error
  (cuML's or the shim's, the next two bullets), C1 and C3 below:
  - T1: max|c̃ − c̃*| ≤ 128·u·κ̃′²·max(max|c̃*| + C1, 1) + C1.
  - T3: the residual cosine is invariant under D, the weights' power and
    y's power, so only κ changes: ≤ 64·u·κ̃′·S + C3.
  - T2: b − b* = (b − (ȳ − x̄ᵀc)) − x̄ᵀ(c − c*) exactly, so
    |b − b*| ≤ B4/Σw + 2^(−e_y)·Σⱼ|x̄ⱼ|D_j·B1 over the kept columns (a
    dropped column's c_j and c*_j are both 0), B1 and B4 T1's and T4's
    bounds. T2 is therefore a corollary of T1 and T4: whenever both pass,
    it passes. It is kept as a check because it is cheap and reports the
    intercept on its own. The earlier 8·u·κ·max|y| left out x̄ᵀ(c − c*),
    which grows with the means where κ̃ does not.
  With κ of the unscaled X these bounds could not fail on breast-cancer raw
  float32 (κ = 7.96e5, κ̃ = 390): coefficients halved, with b consistent,
  passed all four (review r1 H1). In the staged coordinates T3 refuses them
  at 307 to 316 times its bound on raw float32 (0.9·c*: 61 to 63; c = 0: 614
  to 633), and T1 at 2.3e8 on raw float64; T1 alone does not, its κ̃² term
  being 128·2⁻²⁴·389.6² = 1.16 in float32, so the halved fit sits at 0.43
  to 0.46 of it (unchanged by C1 and C3 below: the raw columns' means are
  within a few spreads of 0).
- **L1-e, cuML's centring error (L3r, #111).** Since #112 OLS centres in
  the shim (next bullet), so this model now covers ridge (#161) and the
  host simulations (`check-lstsq-fit #:means 'device`). With an intercept cuML
  centres the staged problem with its own means, x̂̄ⱼ = x̄ⱼ + εⱼ and
  ŷ̄ = ȳ + ε_y, bounded as T4 bounds them: |εⱼ| ≤ ε̄ⱼ = γ_h·Σw|xⱼ|/Σw and
  |ε_y| ≤ ε̄_y = γ_(h_y)·Σw|y|/Σw, h and h_y for raft's order and the row
  count (next bullet; h_y = h but for the weighted ȳ). Rounding to the dtype makes |εⱼ| at least about u·|x̄ⱼ| in any
  order, and the staging normalises the spread, not the mean, so nothing
  in κ̃ bounds it (review r2 M1). Write X_c, y_c for the data centred
  exactly (X_cᵀW1 = 0, 1ᵀWy_c = 0), so cuML solves with X̂_c = X_c − 1εᵀ
  and ŷ_c = y_c − ε_y·1. For any c, with r = y_c − X_c·c (1ᵀWr = 0),
  X̂_cᵀW(ŷ_c − X̂_c·c) = X_cᵀWr + Σw·ε·(ε_y − εᵀc)
  exactly: the residual the host measures differs from the one the solver
  makes small by Σw·ε·(ε_y − εᵀc).
  - κ̃′: cuML solves with G̃ + Σw·Dεεᵀ D, whose top eigenvalue is at most
    λ̄ + Σw·‖Dε̄‖₂² (λ̄ the outer bracket's upper end) and whose bottom one
    is at least λ̲, so κ̃′² = (λ̄ + Σw·‖Dε̄‖₂²)/λ̲ bounds the condition of
    the problem it solves, and both solver terms use it. Without an
    intercept ε = 0 and κ̃′ = κ̃. The shift is not small: on breast-cancer
    float32 κ̃′/κ̃ is 1.008 and 1.056 at 2¹⁰ (unweighted, weighted), 1.12
    and 1.69 at 2¹²; float64 1.000.
  - C3: the solver's cosine is ≤ 64·u·κ̃′ in its own norms,
    ‖x̂_c,j‖² = ‖x_c,j‖² + Σw·εⱼ² and ‖ŷ_c‖² = ‖y_c‖² + Σw·ε_y², so
    S = √((1 + maxⱼ Σw·ε̄ⱼ²/‖x_c,j‖²)·(1 + Σw·ε̄_y²/‖y_c‖²)) and
    C3 = maxⱼ Σw·ε̄ⱼ·(ε̄_y + Σₖ ε̄ₖ|cₖ|)/(‖x_c,j‖·‖y_c‖), over the kept
    columns, norms weighted, c as returned.
  - C1: at the exact solution c̃ of cuML's problem the left side is 0, and
    at c* X_cᵀWr* = 0, so (G + Σw·εεᵀ)(c̃ − c*) = Σw·ε·(ε_y − εᵀc*).
    Staged (the weights as staged, in Σw too), with ẽ = Dε, t̃ =
    2^(e_y)·(ε_y − εᵀc*) and |t̃| ≤ τ = 2^(e_y)·(ε̄_y + Σₖ ε̄ₖ|c*ₖ|):
    - first order: G̃ + Σw·ẽẽᵀ ⪰ G̃, so ‖c̃ − c̃*‖₂ ≤ ‖Dε̄‖₂·Σw·τ/λ̲;
    - Sherman–Morrison: c̃ − c̃* = Σw·t̃·G̃⁻¹ẽ/(1 + Σw·q), q = ẽᵀG̃⁻¹ẽ, and
      ‖G̃⁻¹ẽ‖₂ ≤ q^½/λ_min^½, so ‖c̃ − c̃*‖₂ ≤ τ·√Σw/√λ̲·√(Σw·q)/(1 + Σw·q)
      ≤ τ·√Σw/(2√λ̲), as x/(1 + x²) ≤ ½. It holds for any ε in the box,
      with no smallness assumption.
    C1 is the smaller of the two, over the kept columns, a bound on
    max|c̃ − c̃*|. The solver's own error is about c̃, so T1's first term
    takes max|c̃| ≤ max|c̃*| + C1. On breast-cancer float32 the first-order
    form is 358 and 2465 times max|c̃*| at 2¹⁰ (unweighted, weighted), 5833
    and 40449 at 2¹²; the cap is 3.7, 9.6, 15 and 39 times. Three host
    cases, each solved exactly with its means moved inside the ε̄ box
    (`linear-laws-centring-test`), make C1 decide T1:
    - two well-conditioned float32 columns offset by 2¹⁶ (an 8 × 8 grid),
      their means moved by ε̄ along G̃'s bottom eigenvector: the
      first-order term is the one used (0.022 against a cap of 0.164), and
      T1 is 0.62 of its bound with C1 and 51.9 without it;
    - the same grid offset by 2²⁰, moved to the box's edge along the
      bottom eigenvector, where Σw̃·ẽᵀG̃⁻¹ẽ = 0.77 and x/(1 + x²) is 0.99
      of its ½: the cap is the term used (2.62 against 5.57), and T1 is
      0.75 with it and 1.50 with it halved, so a cap too small by 2
      fails, and a removed cap (C1 then the first-order 5.57) lets the
      halved check pass. The review's 2²² point, Σw̃·ẽᵀG̃⁻¹ẽ = 1, is in
      the box but moves t̃ by a quarter of τ (T1 0.22, 0.43 halved), and
      at 2²⁰ that point is outside the box (1.14 times ε̄₁);
    - the real-data case, breast-cancer float32 offset by 2¹⁰ weighted,
      its means at a point of the ε̄ box found by local search (review
      r4): C1 is the cap (19.0 against 4886), and T1 is 0.079 with C1 and
      1.46 without it. It does not test the cap's size (T1 is 0.15 with
      the cap halved and 0.53 at a tenth); the 2²⁰ grid case does.
    Breast-cancer discriminates C1 at 2¹⁰ weighted (1.46 without it) and
    at 2¹² (about 1.13 unweighted and 1.02 weighted), not on the kept arm,
    2¹⁰ unweighted (0.60). Across the four arms the corners signed like the
    bottom eigenvector move c̃ by 0.9 to 2.1, and points found by local
    search by 2.3 to 6.2; an earlier probe that tried only multiples of the
    bottom eigenvector found 1.4·10⁻³.
  - On breast-cancer float32 offset by 2¹⁴, the exact solve of the problem
    centred with raft's medium-kernel means (simulated on the host,
    `linear-laws-centring-test`) has a cosine of 1.32 times 64·u·κ̃: a
    perfect solver fails T3 without C3. With C1 and C3 it meets all four
    laws. With ε̄ at its worst case the float32 T3 bound at c* is 0.042
    (2¹⁰ unweighted), 0.162 (2¹⁰ weighted), 0.665 (2¹² unweighted) and
    2.61 (2¹² weighted), and 10.8 at 2¹⁴ unweighted. A consistent b is
    exact by construction, so T4 cannot see a coefficient error, T2
    follows T1, and C1 leaves T1 loose: T3 is the only guard, and from
    2¹⁰ weighted on it passes materially wrong fits (0.9·c* at 0.62 of
    T3's bound at 2¹⁰ weighted, 0.15 at 2¹² unweighted, 0.04 at 2¹²
    weighted; review r3 M1). The device's means are far better than their
    worst case; the bound does not assume so. The library fix (#112, next
    bullet) removes the term for OLS.
- **L1-e, the shim's centring (#112).** OLS with an intercept, every
  algorithm and both dtypes, stages X and y centred by the shim's
  compensated means (`centres_of`: the planner's mean v̄ⱼ in double and
  the spread pass's remainder ρⱼ; `target_centre` for y), each value
  (v − v̄) − ρ rounded once to the dtype and uncounted rows 0
  (`stage_centred`), calls olsFit without an intercept, and takes
  b = 2^(−e_y)·((ȳ + ρ_y) − Σⱼ(v̄ⱼ + ρⱼ)·c̃ⱼ), summed in double in column
  order and rounded once (`weighted_intercept`, CD's). The staged columns'
  weighted means are then within ε̄ⱼ of 0, where, with MADⱼ = Σw|xⱼ − x̄ⱼ|/Σw
  and h = `column_sum_roundings` (256 + 3 + ⌈⌈n/2048⌉/256⌉ + 8: 268 up to
  2¹⁹ rows; `vector_reduce` for y is the one-column case):
  ε̄ⱼ = u_T·MADⱼ + γ_(h+3)(u_d)·(MADⱼ + γ_h(u_d)·Σw|xⱼ|/Σw).
  v̄ⱼ is a sum of h roundings, so |v̄ⱼ − x̄ⱼ| ≤ γ_h(u_d)·Σw|xⱼ|/Σw; ρⱼ sums
  w(v − v̄) with the product, the sum and the division, so its error is at
  most γ_(h+3)(u_d)·(MADⱼ + |v̄ⱼ − x̄ⱼ|), and v̄ⱼ + ρⱼ carries only that; the
  final rounding moves each value by at most u_T·|v − x̄ⱼ|, whose weighted
  mean is u_T·MADⱼ. ε̄_y is the same on y. `check-lstsq-fit` takes this ε̄
  by default (`shim-means`, `check-lstsq-fit`'s `#:means`; `device-means` is cuML's) in C1, C3 and κ̃′, and T4's
  sum is Σw·(u·|b| + γ_(d+3)(u_d)·(|ȳ| + Σⱼ|x̄ⱼcⱼ|) + δ_y + Σⱼ δⱼ|cⱼ|), δ
  being ε̄ less its u_T·MAD term: the host formula's d + 3 double
  roundings, the final rounding of b, and the centres' double errors (the
  staged values' rounding does not enter b). u_T·MADⱼ dominates, so ε̄ no longer grows with the
  offset and C1 and C3 vanish against T1's and T3's first terms. Float64
  takes the same path: its old centring was already near u·|x̄|, and one
  code path is kept. Ridge keeps cuML's centring (#161).
  The sklearn twin's `fit_centred` centres with the same formula but numpy's
  pairwise sums, where `column_reduce` sums in its tree. Both v̄ⱼ + ρⱼ are
  within γ_(h+3)(u_d)·(MADⱼ + γ_h(u_d)·Σw|xⱼ|/Σw) of x̄ⱼ, so they differ
  by twice that, second order against MADⱼ. Each centred value
  fl(fl(v − v̄) − ρ) rounds twice in each, so the two differ by at most
  4u_d·|v − x̄ⱼ| plus that second-order term: the twin and the shim solve
  the same problem up to a componentwise perturbation η = 4u of X and y
  (`mean-order-roundings`). Least squares moves c by at most
  η·κ·(2 + (κ + 1)·‖r‖/(‖X‖‖c‖)) relative to its size to first order
  (Wedin), in 2-norms with ‖ΔX‖₂ ≤ η‖X‖_F ≤ η√rank·‖X‖₂; the test
  measures max|Δc| against `fit-size` ≥ max|c| ≥ ‖c‖₂/√d, so the norms cost
  √rank·√d ≤ d. The P1 cases have ‖r‖ ≤ 0.058·‖X‖₂‖c‖₂ (exact, with an
  intercept, so the premise ‖r‖ ≤ ‖X‖‖c‖ holds). The two cuML solves run
  on those different inputs, so neither solve's own rounding cancels: each
  adds its forward error, at worst the normal equations' u·κ²
  (`solve-roundings` 2). The twin holds float64 fits with an intercept to
  u·d·(η·κ·(3 + κ) + 2κ²)·`fit-size`. The 2κ² is a nominal constant for
  the two solves, not a bound on them: a solve's forward error is u·κ²
  only up to a constant its analysis leaves open, and 1 per solve is the
  stated choice. The intercept is covered only because x̄ ≈ 0 on P1:
  b = ȳ − x̄·c moves by Σⱼ|x̄ⱼ||Δcⱼ|, small against the bound there and not
  covered for a design with a large x̄. That law does not discriminate the
  float64 centring: a constant error δⱼ in a centre enters c only at second
  order (the centred columns and y sum to 0, so Xᵀ(δ_y·1) and the Gram's
  cross terms vanish) and b within u·|x̄ⱼcⱼ| ≤ u·`fit-size`. A plain mean in
  double (part 2's mutant shim) passes it on P1 and on P1's first case
  offset by 2²⁰, so float64 centring is discriminated only by the offset
  arms (`offset-law-arms`, the breast-cancer offset set). In float32 the final
  rounding to the dtype absorbs the two sums' last bits, and those fits are
  held bitwise, as is every fit without an intercept.
- **L1-e, T4's intercept term (L3r, #111).** With an intercept every
  algorithm returns b = ȳ − Σⱼ x̄ⱼcⱼ from its own c, x̄ and ȳ the weighted
  means, so for any c the T4 sum is Σᵢ wᵢ(yᵢ − b − xᵢ·c) = Σw·(ȳ − Σⱼ x̄ⱼcⱼ − b)
  exactly: T4 sees the rounding of that formula, never c's error. cuML's
  preProcessData takes x̄ⱼ and ȳ with raft's `mean` (sum, then times
  fl(1/n)) or `weightedMean` (Σ v·w over Σw, Σw by `raft::stats::sum`)
  over the n rows the shim passes (the positive-weight rows). Every sum
  but one goes through raft 26.08's coalesced reduction
  (`coalesced_reduction-inl.cuh`): x̄ⱼ, the unweighted ȳ and Σw. The
  weighted ȳ, `weightedMean<true, false>` on the n × 1 labels
  (`glm/preprocess.cuh:64`), is row-major and not along rows, so
  `linalg/detail/reduce.cuh:39-41` sends it to the strided reduction (next
  bullet but one). In the coalesced one each thread sums its strided rows
  with Kahan–Babuška–Neumaier compensation (at most 2u), the partials meet,
  and the compensation is added once:
  - thin (n ≤ 512, or many columns and n < 2048): a 32-lane warp tree,
    5 levels, so 8 roundings;
  - medium (below 2¹⁷ rows): a cub raking block reduce of 256, 7 serial
    adds and 5 levels, so 15;
  - thick (2¹⁷ rows or more, fewer columns than SMs): the medium count in
    each of 64 blocks per column (15), then a thin pass over the 64
    partials, a two-term KBN that is exact, 5 levels and the final add (6),
    so 21.
  The sum's count s is 15 below 2¹⁷ rows and 21 at or above, and
  |x̂ⱼ − x̄ⱼ| ≤ γ_h·Σw|xⱼ|/Σw with h = s + 2 unweighted (the reciprocal and
  the product: 17, 23) and h = 2s + 2 weighted (the products, the sum, the
  division and Σw's own s: 32, 44).
  - The weighted ȳ (review r3 M2): `stridedSummationKernel`
    (`linalg/detail/strided_reduction.cuh`) runs blocks of 8 × 32 threads,
    of which the 32 in column 0 work on a single output, over G =
    min(8192, ⌈n/512⌉) blocks (lines 147-155). Each thread KBN-sums its
    rows (lines 37-49, Fast2Sum exact under the branch), each block
    atomically adds its 32 thread sums, keeping each add's exact error in
    the compensation (lines 63-69), and accumulates the compensations by
    atomic add (line 70). The block's partial is fl(sum + compensation),
    and the G partials are atomically added onto the output, which is an
    exact 0 beforehand (lines 75 and 141), in no fixed order. Per term:
    one rounding for w·y, two for the block (the final add, and one more
    for the rounded accumulation of the compensations, a second-order
    (n_t + 30)(n_t + 32)·u² with n_t = ⌈n/(32G)⌉ rows per thread, at most
    u while n ≤ 2²⁹ in float32, where n_t ≤ 2048 and the term is about
    0.26u; it exceeds u from n_t = 4066, so `weighted-y-roundings`
    refuses n > 2²⁹), and G − 1 for the grid's adds, so G + 2;
    then Σw's s and the division. The weighted ȳ's count is h_y = G + 3 +
    s: G + 18 below 2¹⁷ rows, G + 24 at or above, up to 8216 once G is
    capped (n > 8191·512). The review's G + 19 counted the first grid add,
    onto the exact 0, as a rounding. h_y is 20 on breast-cancer (G = 2)
    and 28 on the 5000-row law case (G = 10), below the coalesced 32, and
    passes it from 7169 rows (G = 15). L2-g corroborates the atomics:
    weighted fits stop repeating bitwise between 1000 rows (G = 2, whose
    two adds onto 0 commute) and 2000 (G = 4). T4's ȳ term and ε̄_y (C1,
    C3) use h_y; x̄ⱼ keeps h. A host case (`linear-laws-centring-test`,
    2¹⁵ weighted float32 rows, G = 64, one partial 1 + 2⁻²³ and 63 just
    over half its ulp, added largest first) has b = ŷ̄ at 1.92 times T4’s
    bound under the coalesced count and 0.764 under h_y.
  postProcessData's gemm 1×d·d×1 adds
  γ_d·Σ|x̂ⱼcⱼ| in any order, and the subtraction u·|b|. T4's bound is
  therefore γ_(h_y)·Σw|y| + u·Σw·|b| + (γ_h + γ_d)·Σⱼ(Σᵢwᵢ|xᵢⱼ|)·|cⱼ|, b and c
  as returned: every term is the worst case for the device's order, so the
  bound is one model (the earlier ȳ term, 4·√n·u·‖y‖₂·max w, was
  probabilistic and about 4 times smaller on breast-cancer). The earlier
  u·Σw·(|b| + Σⱼ|x̄ⱼcⱼ|) counted one rounding per term. Breast-cancer
  offset by 2¹⁰ with means summed serially in float32 (the review r1
  t4sim case, `linear-laws-centring-test`, which computes the old term
  and asserts the residual sum exceeds it) is 18.9 times the old bound
  and 0.63 of this one; the device's compensated reduction keeps x̂ⱼ
  near its first rounding, so the GPU offset set does not tell the two
  apart (at most 0.56 of the old bound). A serial float32 sum of 569
  values makes up to 568 roundings, so serial order is outside this
  model (h = 17 is raft's medium kernel) and the 0.63 is an empirical
  margin; the case stands as the old term's discriminator, not as a
  consequence of the model.
- **L1-e, the offset set (L3r, #111; #112).** Breast-cancer with every
  column plus a power of two, every algorithm, at 2¹⁰, 2¹² and 2¹⁴,
  unweighted and weighted, in both dtypes (`offset-law-arms`, shared by the
  GPU file and the host mutation test). The host test takes the exact c*
  scaled by 0.9 with a consistent intercept on every arm and requires a law
  to fail: T3 at 61.4 to 63.3 in float32; T1 at 4.6·10⁷ to 4.9·10⁷ and T3
  at 3.3·10¹⁰ to 3.4·10¹⁰ in float64. It also requires, on every arm, that
  a halved intercept fail T4 (1.7·10⁷ of its bound in float32, 7.1·10¹³ to
  7.8·10¹³ in float64), and on every float64 arm that c* moved by a tenth
  of ‖c̃*‖ along G̃'s bottom eigenvector fail T1 (4.8·10⁷ to 7.9·10⁷).
  In float32 0.99·c* fails T3 at 6.1 to 6.3 on every arm. Along the
  bottom eigenvector a tenth of ‖c̃*‖ passes every law, ‖c̃*‖ fails T1 on
  the weighted arms (1.46 to 1.54) and passes unweighted, and 5·‖c̃*‖ fails
  T1 on every arm (4.42 to 7.70): T1's κ̃² term is 128·u·κ̃² ≈ 1.16, so a
  move of order ‖c̃*‖ in the worst-conditioned direction is inside the
  model's allowed error. Under cuML's centring (before #112) the float32
  arms but 2¹⁰ unweighted passed 0.9·c*, and the shim refused 2¹⁴ weighted
  by V13 (the eig solve: residual cosine 7.7·10⁻³ > 2⁻⁸), a sound problem
  (κ̃ = 389) refused because cuML centred with its own float32 means; the
  compensated centring makes ε̄ small enough for the laws to discriminate
  on every arm, and accepts 2¹⁴ weighted.
- **L1-e, ordering.** The workspace bound (V7) is checked after staging is
  planned, so it follows the compacted row index, plan_staging's d-sized
  scratch, the column profiles and, for svd, a gesvdj info handle; all are
  freed on the refusal. This departs from spec §3's "every refusal before any
  allocation", as spec §2.7 orders it. Racket refuses a non-boolean
  `fit-intercept` (V8's half; the algorithm half stays in C, after V1) and a
  non-real intercept (W7's half; a non-finite one stays in C, after W1–W6)
  before any view check, so they precede V1 and W1.
- **L1-e, intercept overflow.** A finite solve whose unscaled intercept
  overflows the dtype is refused with "y: the intercept exceeds the {dtype}
  range", after V14; it is not in the spec's V table.
- **L1-f.** `define-estimator` takes `#:needs-y`: y is positional, a missing y
  is refused, and `[score …]` passes y through.

## Decisions recorded in leg L2 (#88)

- **L2-a.** Ridge's penalty is not invariant under per-column scaling, so
  every kept column is scaled by one shared power of two 2^s and alpha by its
  square (`shim/linear_model/src/ridge_staging.cpp`). With e_j L1's capped
  per-column exponent, c_j = −ilogb(max|x_j|) + reach (L1's cap), H = 16
  (float32) or 64 (float64), F = H/2 and 4^k L1's weight power,
  s = min(min_j e_j + H, min_j c_j, max(⌊(2H − ilogb(α·4^−k))/2⌋, min_j e_j + F)),
  so the larger of the widest staged spread² and the staged α′ = (T)(α·4^s·4^−k),
  rounded once from double, sits near 2^(2H), and the widest staged spread never
  falls below 2^F: `ridge.cuh` zeroes singular values ≤ 1e-10 ≈ 2^−33, and with
  the widest at 2^F what it can drop is under 2^(−33−F) of the fit, 2^−17 u
  (float32) and 2^−12 u (float64). Without the floor, α/σ²_max past 2^98
  (float32) or 2^208 (float64) gave wrong or zero coefficients (review H1).
  Past the floor α′ grows with α; an α′ past the dtype's range is refused
  (`alpha: expected at most {bound} for this X in {dtype}`), measured from
  α/σ²_max = 2^111 to 2^112 (float32) and 2^959 to 2^960 (float64) on
  `normal-case 200 3 0` and `200 7 1` weighted; up to the edge the error equals
  the error at 2^90 (float32) or 2^200 (float64). Past the floor the staged
  coefficients b′ ≈ X′ᵀy′/α′ shrink with α′ and can go subnormal; what that
  costs is below u·max|c|, so R1 does not see it. With y's correlation to X at
  2^−20 to 2^−30 (float32) or 2^−40 to 2^−60 (float64), on dtype-rounded data,
  the fit is off by 1.6e-2 to 7.7 (float32) and 7e-6 to 8.3 (float64) of
  max|c*| (review r1 H-b), but rel·corr/u stays within 0.05 to 0.3 at every
  α from α/σ²_max = 1 (no floor) to the edge: the error is the u/corr
  cancellation in X′ᵀy′, which R1's 128·u·κ bound leaves out, not the floor.
  A column 2^−40 narrower than the widest (float32, corr 1) loses its own
  coefficient past α/σ²_max ≈ 2^100 (relative error 0.11 there, 1 at 2^110),
  an absolute error under 2^−40·max|c|; float64 keeps it to 3e-14 up to the
  edge. y keeps L1's power of two, which cancels from α′. Scaling X by 2^a
  with alpha by 4^a, y by 2^c, or the weights and alpha by 4^m moves the fit
  exactly (laws B2–B4).
- **L2-b.** The keyword is `#:solver` (`'auto`, `'eig`, `'svd`), Python
  cuML's and sklearn's name; `'auto` is `'eig`; `'lsmr` is not bound.
- **L2-c.** alpha 0 is L2-i's case α′ = 0: `linear-regression-fit`'s path,
  'eig for 'auto and 'eig, 'svd for 'svd, bit for bit (law B1), so exactly
  collinear X is refused under both solvers as L1's 'eig and 'svd refuse it.
  L1's 'svd covers every shape ridge takes: it already runs the Jacobi SVD for
  one kept column and whenever the kept columns outnumber the positive-weight
  rows, less one with an intercept (L1's `plan_fit`). −0.0 is accepted as 0.
- **L2-d.** NaN, ±inf and negative alpha are refused in C (V8), a non-real
  alpha in Racket; an exact alpha past the double range becomes +inf.0 and
  is refused.
- **L2-e.** After the solve the shim computes, on the staged data,
  g_j = |Σw′(v′_j − v̄′_j)r′ − α′b′_j| / (√Σw′(v′_j − v̄′_j)²·√Σw′(y′ − ȳ′)² + α′·max_k|b′_k|),
  each column's gradient against its cross term's size plus the largest
  penalty term, and refuses the fit when max g > 2^−8 (float32) or 2^−18
  (float64); a penalty term past the double range gives g = ∞. L1's residual
  cosine is its α′ = 0 case, computed by L1's own arithmetic, so it is L1's
  value bit for bit: one `stationarity_cosine`. Until review r3 M1′ the
  penalty term was column j's own α′|b′_j|: once α′ dominated the narrow
  columns' spreads, 'svd's normwise error of about u·max|b| in b_j gave them
  a cosine of about u·σ_wide/σ_narrow, which refused sound three-column fits
  at α from 2^−8·σ²_widest (float64 g = 25 and 30) to 2^10·σ²_widest (L2-k).
  Until review r2 H1 the denominator was √(Σw′(v′_j − v̄′_j)² + α′)·√Σw′(y′ − ȳ′)², the residual
  cosine of the augmented problem [X; √α′·I]. Once α′ ≫ σ′_j² that scales
  column j's gradient down by σ′_j/√α′, so a coefficient the solve zeroed
  passed at about corr·σ_j/√α: float32 columns 2^±44 apart at
  α = 2^30·σ²_narrow, and float64 columns 2^±100 apart at 2^40, returned the
  narrow column's coefficient as 1.7e-41 and 4.7e-92 against 1.4e4 and
  1.0e18, under both solvers. Those fits are now refused, but the same
  zeroed coefficient passes when its column carries under the threshold's
  share of y (L2-k). The check bounds the solve, not the conditioning: a
  float32 'svd fit 4.7× off on exactly collinear columns in the L2-i window
  passes (L2-i).
- **L2-f.** One kept column runs `ridgeFit`'s SVD under either solver
  (`ridgeFit` does this itself); 'svd with fewer positive-weight rows than
  kept columns runs eig, since gesvd aborts there. Both are covered by law R7.
- **L2-g.** Weighted fits with an intercept do not repeat bitwise from about
  2000 positive rows (measured: 2000 rows of `normal-case 2000 7 2` float32
  'eig differ by 1 ulp between runs; 1000 rows repeat), through raft
  `weightedMean` (L1-h); unweighted fits and fits without an intercept repeat.
  The bitwise laws B5–B8 keep weighted intercepted cases at ≤ 1000 rows, and
  both Scribble entries say so. Since #112 OLS centres with the shim's
  means, whose reductions have a fixed order, so its weighted intercepted
  fits repeat (`linear-regression-test`, 100000 weighted rows); ridge
  still centres with raft's (#161).
- **L2-h.** `define-predictor` in `cuml/private/estimator-support.rkt` is
  `define-estimator` with `#:needs-y`, the resources setting, predict and the
  weighted `r2-score` scorer from a predict `/who` (`r2-scorer`);
  `linear-regression` and `ridge` are each one `define-predictor`.
- **L2-i.** Every fit whose staged α′ ≤ u·σ′²_min runs `linear-regression-fit`'s
  path (L2-c), u = 2^−24 (float32) or 2^−53 (float64) and σ′²_min the smallest
  staged weighted (centred with an intercept) spread² among the kept columns,
  from the planner's per-column spread. α = 0 routes before any arithmetic;
  otherwise α′ ≤ 2^−digits·σ′_j² is decided per kept column from frexp
  mantissas and integer exponents (α taken exactly, not as the rounded α′),
  so no quotient can be 0/0 or ∞/∞ and no staged spread can underflow:
  dividing by an ldexp'd σ′_min, which is 0 on float64 columns 2^∓950 apart or
  on a column varying only on a row of weight 2^−1074, made α = 0 a NaN
  comparison and sent it down the ridge path, where those columns got 0
  (review r1 H-a; B1 rows on both). A kept column whose spread is 0 is never
  negligible against α > 0. The penalty is below rounding on every column's diagonal there, and
  the solver's noise eigenvalues of rank-deficient X would pass for α′ (review
  M1: float32 'eig on x₃ = x₁ + x₂ returned min-norm + 1.72·(1, 1, −1) at
  α = 1e-40). The route reuses ridge's checked inputs, staged weights and plan,
  so it costs no second scan, and gives L1's bits and L1's refusals. α′/σ′²_min
  equals α/σ²_min, so the threshold is u·min_j Σw(x_j − x̄_j)² in the caller's
  units; tests check u·σ²_min/2 (L1's bits) and 2u·σ²_min (the ridge solve, R1).
  Measured (`normal-case 200 7 0`, `200 7 1` weighted, `20 2 0`, and 200 rows
  with columns at 2^−13 … 2^13; both dtypes, solvers and intercepts): at 1/4
  and 1/2 of the threshold 64 of 64 fits are L1's bits; at 2 and 4, 64 of 64
  are not, and on the mixed-scale X 12 of 16 of those are refused (float32,
  and float64 'eig): an α just past rounding on the narrowest column is
  ill-conditioned there, where α = 0 fits. Above u·σ²_max the route never
  applies. Between u·σ²_min and u·σ²_max, on mixed-scale X with exactly
  collinear wide columns (x₁ at 2^−13 or 1, x₂ at 1, x₃, x₄, x₃ + x₄ at 2^13),
  'eig is refused at every α measured, and 'svd is accepted with a null-space
  error the gradient cosine cannot see: up to 4.3e4·max|c*| (float64, α =
  2u·σ²_min) and 4.7·max|c*| (float32, columns at 1). Every accepted fit is
  within u·κ_α (at most 1.8·u·κ_α, κ_α = (λ_max + α)/α ≥ 1/u there), so the
  bound holds but says nothing, and the Scribble discloses the window.
  Review r1's detector 2, the condition of the column-equilibrated Gram
  D⁻¹X′ᵀWX′D⁻¹ + α′D⁻² (D the staged spreads) run only in the window, is
  not adopted: measured exactly (`.scratch` probe p10, the window rows above
  and Q2, no intercept), u·κ is ≥ 8 on every window row, but 0.10 on Q2
  (float32), over any 2^−10 threshold, and 1679 on Q2 with x₁ at 2^−20, a fit
  'svd solves to 7.1e-5: a column damped far past its spread by α′ inflates
  the largest eigenvalue, so it refuses good fits. Equilibrating
  X′ᵀWX′ + α′I by √(σ′_j² + α′) instead (unit diagonal) gives u·κ ≥ 8 on
  every window row, 8.3e-8 on both Q2 rows (float32), 1.5e-16 (float64) and
  ≤ 2.9e-10 on the nearly collinear eps rows: it separates them, but is not
  the ruled detector; an owner decision.
  Columns of very different scales without collinearity are the window's
  other case (review r2 H1): two columns 2^±g apart, α = 2^k·σ²_narrow. Under
  L2-e's old normaliser both solvers returned the narrow coefficient as 0
  (relative error 1) at float32 g = 44, k = 30 and 57, g = 60, k = 57, and
  float64 g = 100, k = 40; the old check also accepted g = 44, k = 15, 20 and 40
  and g = 100, k = 57, unmeasured against the oracle there. With L2-e's
  normaliser each of these fits, y = a + b + noise, is refused, at cosine
  0.59 to 0.60. When the narrow column carries under 2^−8 (float32) or 2^−18
  (float64) of y, the same fits are accepted and wrong (L2-k). Every fit at
  float32 g = 8, 13 and 20 (k from −10 to 57) and float64 g = 30 is
  unchanged: accepted within 3e-7 (float32) and
  8e-16 (float64) of the ridge solution, or, at float32 g = 20 and k ≤ 10,
  refused as before. The collinear window rows above are unchanged by it:
  'svd is still accepted there, and 'eig still refuses the wide-at-2^13 rows
  and fits the all-at-1 rows to 1.7e-4 (float32) and 1.9e-13 (float64).
  The exact α (not α′ rounded in the dtype) moved the route where α′ is 0 or
  subnormal in T but α > u·σ²_min exactly (review r2 M3): such a fit took
  L1's path before and takes the ridge path now. On float32 columns 2^±60
  apart, α/σ²_narrow from 2^−23 to 2^56, L1's bits had been off the ridge
  solution by 9.8e-4 at 2^−10, 0.999 at 2^0 and 1e3 to 1e17 beyond; those
  fits are now refused, including 2^−23 to 2^−20, where L1's answer was
  within 8.3e-7. The rule is kept, since it refuses misfits the old one
  returned silently. Pinned by the gtest
  `AnAlphaRoundingToZeroInTheDtypeIsNegligibleOnlyUnderRounding` (staged
  spreads 2^120 apart, α′ = 0 in float32 with α at and over u·σ′²_min) and the
  float32 g = 60, k = 0 refusal rows; deciding from the rounded α′ fails both.
- **L2-j, refusal and accuracy.** A fit is refused when L2-e's max g passes
  2^−8 (float32) or 2^−18 (float64). An accepted fit's coefficients are off
  the ridge solution by about
  u·(σ²_max + α)/(σ²_min + α) + u·σ_max·‖y‖/((σ²_min + α)·max|b|), relative
  to the largest coefficient max|b|, σ² the eigenvalues of XᵀWX with X
  centred by its weighted mean with an intercept. The second term is the
  cancellation in X′ᵀy′; at κ ≈ 1 it is about u/corr(y, X), so it dominates
  when y is nearly orthogonal to X (review r2 M2; until review r3 M2′ it
  lacked the 1/max|b| and was not relative). Measured at κ ≈ 1: float32 with
  corr 2^−10 is off by 1.3e-5 (u/corr 6.1e-5, the first term 7.6e-6), corr
  2^−30 by 7.65 (u/corr 64), and float64 corr 2^−60 by 8.30 (u/corr 128). A
  narrow column's own coefficient can lose everything inside that bound:
  float32, a column 2^−40 narrower than the widest, past α/σ²_max ≈ 2^100
  (L2-a). The R1 laws run on `normal-case` data (noise 1/10, corr ≈ 1), where
  the second term is about u.
  Q2's float32 columns at 2^−13, 1, 2^13, 1 at α = 1 are past the threshold:
  'eig is refused and 'svd is within 2^−10·max|c*| of the ridge solution. On
  p3's collinear X both solvers are refused, as L1's 'eig and 'svd refuse it.
- **L2-k, the scope of the check.** Every silently wrong fit found in
  review (the L2-i window, review r2 H1, review r3 H1′) lies where
  u·κ_α ≥ 1. There the wrong answer is stationary to rounding, so L2-e's
  check is a best-effort detector, not a bound. A sound refusal needs a
  solve equilibrated per column, which `ridgeFit`'s scalar α cannot give
  (#104); no further detector is added in L2. #104 closes the L2-i window
  for 'svd only (L2-l). The Scribble says the
  coefficients are accurate to about u·κ_α, and that past u·κ_α ≥ 1 a fit may
  be refused or returned wrong under either solver.
  Measured cases (review r3 probes r1, r4, r5, r6; `.scratch` runs at r4):
  - Accepted and wrong (H1′): columns 2^±g, α = 2^k·σ²_narrow,
    y = a + 2^−m·b + 2^−20·c with c independent, so the narrow column carries
    about 2^−m of y and its coefficient is still max|c*|. A solve that zeroes
    it leaves a cosine of about 2^−m. float32 g = 44, k = 30 and 57, and
    g = 60, k = 30, are accepted at m = 9, 10, 12 and 16 with relative error
    1.0 (g = 44, k = 30, m = 9: 1.4e-41 against 31.8), and refused at m = 4,
    7 and 8 (cosine 0.064, 8.1e-3, 4.0e-3). float64 g = 100, k = 40 and 57,
    and g = 300, k = 57, are accepted at m = 19, 20 and 24 (g = 100, k = 40,
    m = 19: 3.8e-92 against 2.1e12) and refused at m = 17 and 18. Both
    solvers and both intercepts agree on every row. The float32 g = 44,
    k = 30, m = 9 and float64 g = 100, k = 40, m = 19 rows are pinned as
    known accepted-wrong fits in `ridge-refusal-test`, so a future detector
    flips them consciously.
  - Refused and sound (review r3 M1′, fixed in L2-e): three correlated
    columns, one or two of them 2^±g apart (a, a + b, c + a/2 and
    reorderings), α = 2^k·σ²_widest. Under the own-coefficient penalty term,
    'svd was refused on 34 fits of probe r1 and 50 of probe r4 (float32
    g = 10 and 13, float64 g = 25 and 30), at cosines up to 0.133 and at
    κ_α ≤ 3.6 for k ≥ 0. With the normwise term every one is accepted, within 5.1e-7
    (float32) and 6.1e-15 (float64) of max|c*|. Probe r4's 240 fits match the
    pre-r2 normaliser's row for row. Probes q1, q4 and r2's edges keep every
    decision: the H1 rows stay refused at cosine 0.59 to 0.60, and r5 and r6
    are unchanged. Pinned by the float32 g = 10, k = 10 'svd row in
    `ridge-refusal-test`.
  Over the L1 and L2 test files (3209 tests) the largest accepted cosine
  outside the pinned H1′ rows is 4.0e-4 (float32, Q2 'svd) and 2.7e-15
  (float64) under either penalty term. The pinned rows sit at 2.0e-3 and
  1.9e-6, just under the threshold. The two M1′ rows fall from 0.133 and
  0.129 to 4.1e-7, and every α′ = 0 cosine (17892) is unchanged bitwise.
  Q2 is unchanged: float32 'eig refused at 0.385 and 0.203, 'svd accepted at
  4.0e-4 and 7.9e-5; float64 accepted at ≤ 1.2e-8 ('eig) and 1.7e-13 ('svd).
- **L2-l, the window refusal (#104) and float32 'qr / 'svd-qr (#102).** One
  device routine (`linear_model/src/gram_condition.cu`, its host Ritz
  helpers in `ritz.cpp`, its cuSOLVER calls in `symmetric_eigen.cpp`, its
  policy in `conditioning.cpp`) bounds κ′, the
  condition number of D⁻¹(X̃ᵀWX̃ + α′I)D⁻¹ with D² = σ′_j² + α′ (X̃ the staged
  X centred with float64 means under fit-intercept, uncentred without), from
  below, without a float64 copy of X. The Scribble states only the contract;
  this is the mechanism. The equilibrated rows Z (z_ik = √w_i·s_k·(x_ik − μ_k),
  s_k = 1/√(σ′_k² + α′), formed in float64 and rounded once to float32)
  are multiplied in float32 runs of at most m rows (`gram_run_rows`), and
  each run's sum is added into float64. At d ≤ 16 one shared-memory pass
  over X (`block_gram.cu`) flushes each thread's float32 sum every
  m = 32 rows (`narrow_run_rows`); above it a strided-batched
  `cublasSgemm` (pedantic math) runs over m-row batches with
  m = clamp(2·bit_ceil(d), 64, 1024): 256 at d = 100, 1024 from d = 512.
  The run length is measured: at 1e6×100 the check takes 23.4, 14.7, 10.6,
  8.8 and 7.6 ms at m = 32, 64, 128, 256 and 1024 (an Sgemm batch writes
  d²/m floats per row), and at d ≤ 16 the flush is free (1e7×10: 4.6 ms
  against 4.4). G̃ is that Gram rounded to float32, α′s_k² added in float32
  on its diagonal, and a float32 `Ssyevd` of G̃ gives eigenpairs
  (μ_j, v_j) (float64 `Dsyevd` cost about 8× the fit at 8000×2000).
  **ε_G is a proven bound on ‖G̃ − G‖₂**, G the exact Gram of the stored X
  under the check's own μ and s, plus α′S². By Higham's inner-product
  bound (Accuracy and Stability of Numerical Algorithms, 2nd ed., §3.1,
  (3.5): |fl(xᵀy) − xᵀy| ≤ γ_m·|x|ᵀ|y| in any evaluation order,
  γ_k = k·u/(1 − k·u)) each run is within γ_m(u₃₂) of the exact sum of
  its float32 products, and by the summation bound (§4.2, (4.4), any
  order) the float64 sum of R = ⌈n/m⌉ + 1 runs is within γ_R(u₆₄) of the
  sum of their magnitudes. With δ = (1 + u₃₂)(1 + γ₅(u₆₄)) − 1 for the
  staging (four float64 operations and the float32 cast) and u₃₂ for G̃'s
  float32 rounding, every entry has
  |G̃ − G|_ij ≤ c·(|Z|ᵀ|Z|)_ij + [i = j]·δ_α·(1 + c)·G_ii, where
  c = (1 + u₃₂)(1 + γ_R)(1 + γ_m)(1 + δ)² − 1 and
  δ_α = (1 + u₃₂)²(1 + γ₂(u₆₄)) − 1 covers α′s_k² and the float32 add.
  The spectral norm is monotone on non-negative matrices (Horn and
  Johnson, Thm 8.1.18) and ‖|Z|ᵀ|Z|‖₂ = ‖|Z|‖₂² ≤ ‖Z‖_F² = Σ_k s_k²σ′_k²,
  which the column moments already give (each σ′_k² divided by
  1 − γ_{n+3} for its own float64 sum). So
  ε_G = c·Σ_k s_k²σ′_k² + δ_α·(1 + c)·max_k G_kk + ε_μ, times 1 + γ_32
  for the host arithmetic (`bound_of` and `gram_error` in `ritz.cpp`),
  about (m + 5)·u₃₂·d: 2.2e-6·d at d ≤ 16, 1.5e-5·d at d = 100. ε_μ is
  the computed mean's rank-one rounding: Σw(x − μ) = 0 for the exact
  weighted mean μ, so the Gram centred at the computed μ̂ is
  G(μ) + W·δδᵀ exactly, δ = μ − μ̂, and its scaled norm
  ε_μ = W·Σ_k s_k²δ_k² joins ε_G. By (4.4) for the float64 sums Σw·x and
  W = Σw (w·x one rounding) and one division,
  |δ_k| ≤ γ_{2n+6}(u₆₄)·(Σw|x_k|/W) with W taken low by γ_n, and
  Σw|x_k| ≤ √(W·σ′_k²) + W·|μ̂_k| (Cauchy–Schwarz), so the moments give it
  (`mean_error`); without an intercept μ̂ = 0 is exact and ε_μ = 0. It is
  5e-8 for a column of mean 2²⁰ and unit sd over 1e6 rows. The |μ̂_k| term
  is loose when a column is constant but for light rows: X = (0 1; 1 1;
  2 1; 3 5) with weights (3, 3, 3, 2⁻¹⁴⁸) has κ′ ≈ 1, but s₂² ≈ 2¹⁴⁸/16
  made ε_μ ≈ 5e14 and the check refused it. When ε_μ exceeds ε_G/8, one
  more float64 pass computes r̂_k = Σw(x_k − μ̂_k); δ_k = r_k/W exactly
  and |r̂_k − r_k| ≤ γ_{n+2}·Σw|x_k − μ̂_k| ≤ γ_{n+2}·√(W·σ′_k²), so
  |δ_k| ≤ (|r̂_k| + γ_{n+2}·√(W·σ′_k²))/W, and the smaller bound is used
  (gtest). r4's
  2·√(1024·d)·u₃₂ assumed independent roundings; aligned ones beat it, and
  it certified two dummies beside a ones column (no intercept, n = 23379
  and 57115), ±1 columns summing to zero (d = 4, n = 4596 and 4818) and a
  Hadamard pair at κ = 2³³ (n = 1024), all exactly or nearly singular;
  the `GramError` gtests pin each as refused, and each fails at d884e9e.
  r4's soundness table may have loaded a stale library (its script staged
  a saved copy, not the head build); the r5 and r6 re-runs read the
  loaded library's sha256 from `/proc/self/maps` in every probe process
  (r6: fdf24ca1, the nix build of the head, the same as the staged copy;
  every count below was the same on f59bdee4).
  The gtest probes link a local build of the same sources. Every refusal
  below came from a Rayleigh quotient past the threshold or a failed
  proof, so no proof was asked to refuse:

  | probe | inputs | accepted at κ ≥ 2³² | paths |
  |---|---|---|---|
  | structured nulls (gtest) | dummies, signs, Hadamard pairs: 335 | 0 | Ritz 317, exact 18, all refused |
  | one-hot, k = 2 to 50 (gtest) | n to 1e6, intercept or k levels and ones: 60 | 0 | Ritz, all refused |
  | aligned roundings (gtest, r6) | sign designs, d = 4 to 16: 280 | 0 | Ritz, all refused |
  | p11 known κ | 344 at κ ≥ 2³², 40 below (all 40 fit) | 0 | |
  | p20 one-hot, spread, factor | 256, 180, 600 | 0 | |
  | p18 factor, 8000×2000 | B = 3 to 40, 40 fits | 0 | |
  | p12 sweep, graded, factor | 488, 90, 32 | 0 | |

  The aligned-rounding search looked for X whose float32 Gram errors line
  up along the null direction, which r4's ε_G would miss: with r4's
  2·√(1024·d)·u₃₂ in place of the proven ε_G it still accepted none of
  the 280, so only the formula's gtest pins it. Ordinary X is still
  accepted: the 40 p11 fits under the threshold, Gaussian and s = 0.05
  correlated X (cost table) and the correlated and twin shapes of
  `gram_condition_test.cpp`. r5's x_j = 33·f + e_j at 20000×100 (retuned
  to 14 and 20 there, where it no longer encloses) is accepted on the
  exact Gram at κ′ ≈ 1.25e5, within 2⁻⁸ of the `Dsyevd` ratio (4 draws,
  gtest); its check costs 8.2 ms (median of 5, warm). The r7 probe
  (`Probe.*`, a local gtest; near pairs, β near h, a cluster at the
  window's edge, light rows of weight 2⁻¹⁴⁹ to 2⁻²⁰; n = 31 to 33, 1023 to
  1025, 4097, 20001; d = 1, 2, 16, 17, 100) ran 2456 inputs and checked
  each of the 1574 acceptances against κ′ from the stored X in long
  double (Jacobi): certified 456, enclosed 2, Ritz 1110, exact 6, none
  past the threshold or under the reference; Ritz refused 564, exact
  318.

  ε_eig = c_eig·√d·u₃₂·μ_max covers `Ssyevd` itself: the computed pairs are
  exact for G̃ + F, ‖F‖₂ ≤ p(d)·u₃₂·‖G̃‖₂ (Householder tridiagonalisation
  and divide and conquer are backward stable; cuSOLVER documents no
  p(d)). c_eig = 16
  (`eigen_error_factor`) is twice the largest ‖F‖ measured as
  max_j ‖G̃v_j − μ_j v_j‖ + μ_max·‖VᵀV − I‖ in float64 (both norms
  spectral), 7.6·√d·u₃₂·μ_max, over factor Grams (x_j = B·f + e_j,
  B = 0, 3, 10, 40, exact x₂ = x₀ + x₁ − x₃, n = 8000) and correlated ones
  (x_j = f + s·z_j, s = 0.05, 0.3, n = 20000) at d = 100, 500, 1000, 2000;
  eigenvalue errors were at most 1.2·√d·u₃₂·μ_max. At 8000×2000, B = 10
  (λ_max ≈ 1980) ε_eig is 0.085 against r2's ε_G of 1.7e-4, which is the term r2
  lacked (p18; the proven ε_G there is 0.12). ε_eig is measured, not proven, so it only plans: it sets the a-priori
  label and the window's reach, and never accepts; nor does any rounding
  model. The check then decides
  in four steps. **Certify:** when μ₁ > ε = ε_G + ε_eig and twice
  (μ_max + ε)/(μ₁ − ε) is under the refusal threshold the plan is
  `certified`, and the enclosure below must prove it; nothing is accepted
  without it. **Enclose:** the enclosure runs when the plan certifies, or
  when ε_G plus the expected residual would certify and its cost is under
  the path the plan takes (`spectrum_enclosure.cpp`, path `enclosed`).
  The expected residual is 0.5·d·u₃₂·μ_max (`expected_residual`):
  ‖Ê‖_F/(d·u₃₂·μ_max) measured 0.04 to 0.2 on x_j = f + s·z_j at 1e6×100,
  1.1 on integer factor draws at 20000×100 and 0.7 to 3.5 on Gaussian X at
  d = 10 to 1000; it binds only where μ₁ is near ε_G, the correlated
  shapes, so a prefilter that rejects them would send certifiable X to a
  window of 99 vectors. A failed enclosure costs its own time: 0.13 ms at
  d = 10 on the device, 0.25 ms at d = 100, 20.6 ms at d = 1000; at
  d ≤ 16 its products run on the host. In float64, from G̃ (the
  lower triangle `Ssyevd` read), V and M = diag(μ): P = G̃V (`Dsymm`),
  Ê = VᵀP − M and Ŵ = VᵀV − I (`Dgemm`). E = VᵀG̃V − M is the symmetric
  residual, VᵀR + (VᵀV − I)·M with R = G̃V − VM; formed whole, its
  (VᵀV − I)·M part cancels against VᵀR (d = 100, s = 0.03: ‖Ê‖_F is
  5.1·√d·u₃₂·μ_max, ‖R‖₂ + μ_max·‖VᵀV − I‖₂ is 4.1, and the same with
  Frobenius norms 14.2). With γ_k = k·u₆₄/(1 − k·u₆₄) and
  |fl(AB) − AB| ≤ γ_k·|A||B| for inner dimension k in any summation order
  (Higham, Thm 3.5), ‖E − Ê‖_F ≤ γ_1‖Ê‖_F + γ_d‖V‖_F(‖V‖_F‖G̃‖_F + ‖P‖_F)
  and ‖W − Ŵ‖_F ≤ γ_1‖Ŵ‖_F + γ_d‖V‖_F², each computed norm enlarged by
  1 + γ_{d²+2}; Frobenius over spectral gives e ≥ ‖E‖₂ and
  η ≥ ‖VᵀV − I‖₂. Weyl's inequality (Horn and Johnson, Thm 4.3.1) puts the
  eigenvalues of VᵀG̃V within e of the μ_j in order, and Ostrowski's
  theorem (Horn and Johnson, Thm 4.5.9) gives
  λ_j(VᵀG̃V) = θ_j·λ_j(G̃), θ_j ∈ [1 − η, 1 + η], when η < 1. So
  λ_min(G̃) ≥ (μ₁ − e)/(1 + η) and λ_max(G̃) ≤ (μ_max + e)/(1 − η) (the
  divisor flips for a negative bound), each rounded outward by 4 ulps;
  Weyl with ε_G bounds κ′ by (λ_max + ε_G)/(λ_min − ε_G), certified when
  twice that is under the threshold. It needs nothing of `Ssyevd` beyond
  the pairs it returned, so an acceptance rests on Weyl's inequality with
  the proven ε_G, Higham's Thm 3.5 for the residual's rounding, and
  Ostrowski's theorem. The gtests pin a correlated Gram it certifies, a
  skew basis whose small residual would hide λ_max = 3 without η, and zero
  computed residuals that still carry their rounding term. **Window:** otherwise it
  is every v_j with μ_j ≤ μ₁ + 16·ε (the reach). This is a plan: with A′
  the exact equilibrated Gram and z its smallest eigenvector, Davis–Kahan
  puts |v_jᵀz| ≤ ε/(μ_j − λ_min) in v_j, so a window that reaches 16·ε
  past μ₁ should hold z, but ε holds the measured ε_eig, so nothing is
  accepted on it. **Exact** is chosen instead when the window has no gap at
  its edge (μ_{w+1} < 2·(μ₁ + reach): the edge cuts a cluster, and a v_j
  just outside can hold as much of z as one inside), when μ₁ < −ε (outside
  the error model), or when the window's pass costs at least the exact
  Gram (the model below). Both
  terms fix p18 on their own: with ε_G alone the window was 11 to 17 vectors
  whose edge cut the bulk (μ₂ ≈ 0.0025, μ_{w+1} ≈ 0.0027 against an edge of
  0.0027), so the gap rule sends it to the exact Gram; with ε_eig the reach
  is 1.35 and the window is the whole bulk, 1999 of 2000, past the cost
  rule. Otherwise A′V for the window and the top vector is formed by two
  float64 kernels over X (a projection per row and vector, a column sum per
  column and vector), in chunks of 8 vectors (`pass_chunk`), so the pass
  keeps one n×8 float64 buffer live; then H = VᵀA′V and S = VᵀV. The
  smallest eigenvalue of the pencil (H, S) (`Dsygvd`, so V need not be
  orthonormal) is the Ritz value, and the top vector's quotient is the
  largest. When μ₁ ≤ reach, one correction step refines the Ritz vector
  against the eigenvectors outside the window (one more single-vector
  pass), and the smaller of the two quotients is used. Both are Rayleigh
  quotients, so their ratio κ′_R ≤ κ′, and the check refuses on it when
  κ′_R reaches the threshold. **The Ritz path accepts only on a proven
  lower bound on λ_min(A′)**, the 2×2 block bound (`window_spectrum` in
  `spectrum_enclosure.cpp`, `block_floor` and `complement_floor` in
  `ritz.cpp`). With P the orthogonal projector onto the span of the w
  window vectors V_w and x = x₁ + x₂, x₁ = Px,
  xᵀA′x ≥ h‖x₁‖² − 2c‖x₁‖‖x₂‖ + β‖x₂‖², so λ_min(A′) is at least the
  smaller eigenvalue of [[h, c], [c, β]],
  min(h, β) − c²/(|β − h|/2 + √((β − h)²/4 + c²)), when
  - **h** bounds λ_min of A′ on span V_w: the Weyl/Ostrowski enclosure of
    the computed window block H_w (symmetrised, its own `Dsyevd` pairs and
    residual bounds), less ‖H_w − V_wᵀA′V_w‖₂ ≤ √(1 + η)·‖F‖ +
    γ_d‖V_w‖_F‖A′V_w‖_F + u₆₄‖H_w‖_F, divided by 1 + η (1 − η if negative)
    because V_wᵀV_w, a principal block of VᵀV, has its eigenvalues in
    [1 − η, 1 + η]. F is the error of the float64 passes: Higham (3.5) on
    each product and sum in them gives
    |F| ≤ γ_{n+d+8}(u₆₄)·(|Z|ᵀ|Z| + α′S²)·|V_w|, so
    ‖F‖₂ ≤ γ_{n+d+8}·(‖Z‖_F² + max α′s_k²)·‖V_w‖_F (`applied_error`);
  - **β** bounds xᵀA′x/‖x‖² for x ⊥ V_w: from G̃'s enclosure (e, η), with
    y = V⁻¹x, V_wᵀx = 0 gives ‖y_w‖ ≤ η‖y‖, so
    xᵀG̃x ≥ (μ_{w+1} − (μ_{w+1} − μ₁)·η² − e)·‖y‖² with
    ‖y‖² ∈ [1/(1 + η), 1/(1 − η)], then less ε_G;
  - **c** bounds ‖(I − P)A′P‖₂: (I − P)A′V_w = (I − P)(A′V_w − V_wM) for
    any M, so with M = H_w it is at most the computed residual
    ‖A′V_w − V_wH_w‖_F (one `Dgemm`, plus γ_{w+1} of its terms) plus
    ‖F‖, over √(1 − η).
  ε_μ is taken from h and added to c; the upper end is G̃'s enclosure plus
  ε_G. Every end an error is added to or taken from (h, β, c, the upper
  end, the enclosed and exact intervals widened by ε_G) and the ratio
  returned as κ′'s bound are rounded outward by 4 ulps (`outward` and
  `widened` in `ritz.cpp`), so no end rests on round-to-nearest (gtest:
  1 + 2⁻⁶⁰ rounds to 1). β never sets the floor end to end: the gap rule
  puts μ_{w+1} at 2·(μ₁ + 16·ε) ≥ 32·ε_G, so a gtest of `window_spectrum`
  on a diagonal G̃ pins its − ε_G (and h's − ε_μ, c's + ε_μ); a light row
  (weight 2⁻⁴⁴) beside a near pair at κ′ = 2²⁶ makes ε_μ ≈ 8·λ_min, and the
  Ritz proof fails and goes exact (accepted on Ritz at weight 2⁻²⁰). The Ritz path accepts when twice their ratio is under the
  threshold and otherwise goes exact. The c² term is second order: on a
  near pair beside two orthogonal columns (2¹⁴ rows, κ′ = 2²²) the bound is
  within 2⁻¹⁰ of κ′ (gtest). It fails where ‖F‖ reaches λ_min, about
  κ′ ≳ 1/(n·u₆₄): the same pair at 2²² rows and κ′ = 2³⁰ goes exact.
  **Exact:** the float64 Gram is formed in m₆₄ = 1024-row batches
  (`exact_batch`, a strided-batched `Dgemm` under pedantic math into a
  part per batch, the parts summed in float64 into the accumulator). By
  (3.5) and (4.4) its error is at most
  ((1 + γ_{m₆₄+10})(1 + γ_R) − 1)·‖Z‖_F² + γ₃·(1 + ·)·max G_kk + ε_μ
  (γ in u₆₄, the 10 for the float64 staging, R = ⌈n/m₆₄⌉ + 1,
  `exact_error`), about 2.2e-13·d at 1e6 rows (γ₁₀₃₄ compounded with γ_R,
  R = 978). A float64 `Dsyevd` with
  vectors and the same enclosure bound its spectrum; the exact path
  accepts when twice (λ_max + ε)/(λ_min − ε) is under the threshold, and
  otherwise refuses with the larger of the `Dsyevd` ratio and the
  threshold. m₆₄ is measured: the exact path took 75, 74, 75, 140 and
  86 ms at 1e6×100 for m₆₄ = 256, 1024, 4096, 16384 and 65536 (1e6×10:
  5.5, 5.4, 6.5, 11.3, 40.3 ms; 2e5×1000: 886, 870, 896, 968, 1090 ms),
  against r5's blocked `Dsyrk` at 312, 377 and 584 ms. What each
  acceptance rests on: certified and enclosed, the enclosure with the
  proven ε_G (a proof); Ritz, the 2×2 block bound on the window block's
  enclosure, G̃'s enclosure, ε_G and the residual (a proof); exact, the
  enclosure of the float64 Gram with its proven error (a proof). Every
  acceptance returns its proven upper bound on κ′. A refusal rests on a
  Rayleigh quotient or on a failed proof, so an X whose κ′ is under the
  threshold is refused only when no path proves it: κ′ within a factor of
  2 of the threshold, or λ_min under the error of the path that reached
  it.
  Without the Ritz step (one vector), exact x₃ = x₁ + x₂ beside a
  near pair x₅ = x₄ + ε·z (ε = 2^−12, 2^−13; n = 1000, 5000; 8 draws; 'qr
  and 'svd-qr) passed the Gram check on 34 of 64 fits (31 then refused by
  the stationarity check, 3 accepted with |c| ≈ 3e4); with it all 64 are
  refused by the Gram check. Beside k near pairs x′ = x + 2^−12·z
  (n = 5000, 4 draws), 632e662's 16-vector cap let 24 of the test's 56 fits
  through the Gram check (k = 16 to 30, 120 more independent columns or
  none), and the reviewer's probe saw 7 of 192 accepted with |c| up to
  4.6e4; now every one is refused by it. The gtests assert the path and
  window the routine chose: k near pairs beside 120 independent columns
  take the Ritz window of k + 1, and collinearity beside an unseparated
  cluster takes the exact Gram. Every column x_j = 10·f + e_j
  at 8000×2000 with exact x₂ = x₀ + x₁ − x₃ (4 draws, 'qr and 'svd-qr)
  passed the Gram check at cac8734 and 632e662 (8 of 8: 2 accepted, 6
  refused by the stationarity check); now all 8 are refused by it. It runs
  before the solve, for
  ridge 'svd only when some kept column is negligible against α′ and some
  is not (the L2-i window), and for float32 least squares under 'qr and
  'svd-qr only (α′ = 0), except wide X or one kept column, which
  `linear_regression.cpp` sends to the Jacobi SVD unchecked (4×5 pinned);
  'auto, 'eig, 'svd and 'svd-jacobi behave as at 099f0c1. Ridge refuses at u·κ′ ≥ 2^−tolerance_bits ("X is ill-conditioned
  for this alpha"), least squares at u·√κ′ ≥ 2^−8 ("X has u*kappa", "X may
  have collinear columns"). Over 30 draws of x₃ = x₁ + x₂ (n = 60 / 1000),
  'qr and 'svd-qr refuse all 60; 'svd and 'svd-jacobi fit 12 / 22 with
  |c| up to 3.5e4 and predictions within 2.2e-3·max|y| (rms 0.005 against a
  residual of 0.1), refusing the rest as not least squares; 'auto and 'eig
  fit 0 / 1 and refuse the rest. Weighted x₁, x₂, x₁ + x₂ (5003 rows),
  float64 'qr fits each effective coefficient (a + ab, b + ab) within
  u·(|own| + |ab|) + 2⁻³⁰ of the exact least squares
  (`linear-regression-refusal-test`). That bound is measured, not derived:
  the back-substitution's c·u·|ab| term needs R's entries, which the test
  does not see, so c = 1 is stated, and the accepted fit's errors are 0.34
  and 0.13 of it; coefficients 30% off beside a 10¹⁵ null component fail
  it. A full one-hot design with an intercept
  (k = 3, 5, 12 levels, n = 500, 5003): float32 'qr and 'svd-qr refuse it;
  'auto / 'eig fit k = 3, n = 500 off the minimum norm (predictions 5e-5) and
  refuse the other five as not least squares; 'svd / 'svd-jacobi fit with
  coefficients 800–5200× max|c*| off the minimum norm and predictions within
  3.3e-4 at 099f0c1 (since #112's centring the null-direction size moves
  with the centred values' bits: max|c| 1.9e3–9.2e4, predictions up to
  1.3e-3·max|y|). Their bound is derived, not picked
  (`linear-regression-one-hot-test`): the centred design X_c has an exact
  null vector v (the levels sum to the intercept), so the exact predictions
  X_c(c* + t·v) are the minimum-norm ones for any t, and the fit's null
  component t ≈ (u_Tᵀr)/σ̃_min, set by the centred values' rounding, enters
  the predictions only through the rounding of c and b to the dtype:
  c = V·z is a d-term sum per coefficient and b one more rounding, so the
  prediction error is at most
  γ_(d+1)(u_T)·(maxᵢ(|b| + Σⱼ|xᵢⱼcⱼ|) + max|y|) over max|y|, the last
  term the range-space error. Its size u_T·max|y| is stated, not derived:
  y rounded to the dtype, δ = fl_T(y) − y with |δᵢ| ≤ u_T·|yᵢ|, moves the
  exact predictions by Pδ (P the projection onto the centred design's
  range), and ‖Pδ‖∞ ≤ ‖P‖∞·u_T·max|y|, where ‖P‖∞ is ≈ 1 for level means
  but not bounded by 1 in general. The test's stub is that error itself:
  the exact fit of y/3 rounded to float32 (the test's own y is exact in
  float32), 500 rows, 3, 5 and 12 levels, is 0.09–0.35% of the bound and
  0.5–5% of it with γ₁ in place of γ_(d+1), so no stub of this kind
  catches that mutant; the float32 'svd and 'svd-jacobi fits do (8 of 12
  fail it).
  This checks predictions, not centring: the offset arms are what check
  the shim's centring. Measured against it (6 shapes, both
  solvers equal): 0.16–0.24 on the head, 0.16–0.37 on the shim before
  #112, so the old 2⁻¹⁰'s 1.34 was the null component's size, not the
  centring's error; ridge at α = 0 and 1e-12 (negligible) matches least squares fit
  for fit. Dropping a level or fitting without an intercept fits under
  float32 'qr within 7.5e-7 of the least-squares predictions; float64 'auto
  gives the minimum-norm fit within 6.4e-14. Nearly collinear X
  (ε = 1/128, 1/4; κ(X) = √κ(Gram), as `solution-kappa` reports it) fits
  within 11.5·u·κ(X) (QR and SVD paths) of the exact solve, pinned at 32.
  'auto and 'eig solve the normal equations, so their error grows as
  u·κ(Gram) = u·κ(X)². Over the p13 sweep (ε = 1/2 to 1/1024, n = 20 to
  5000, 420 draws per ε, dtype and algorithm, 10080 fits) the worst
  error/(u·κ(X)²), float32:

  | ε | 1/2 | 1/4 | 1/8 | 1/16 | 1/64 | 1/1024 |
  |---|---|---|---|---|---|---|
  | worst | 1.79 | 2.04 | 2.21 | 2.69 | 2.58 | 0.19 |
  | at κ(X) | 21.8 | 41.8 | 72.2 | 117.9 | 562.9 | (2 fit) |

  ('auto and 'eig agree; at 1/64, 155 fit and 265 are refused). The test
  pins 27/5·u·κ(X)², with κ(X) = √κ(Gram) as `solution-kappa` reports it,
  twice the worst; a 2.5× smaller share fails it (ε = 1/16, n = 1000).
  Float64 is uncovered (#145): it reaches 7.7·u·κ(X)² at ε ≥ 1/64 and 40.3
  at 1/1024 (κ(X) 10764), and no test pins it. x₂ = x₁ + 3 is
  refused with an intercept and fits without. Measured in floating point
  (p104, n = 60, exact float64 Gram): window cases with exactly collinear
  wide columns give u·κ′ ≥ 7.99 (float32) and ≥ 0.35 (float64, where κ′
  saturates at double rounding; exact ≥ 8), Q2 float32 8.3e-8 to 8.7e-8,
  nearly collinear float64 columns ≤ 7.4e-8: ≥ 10^6 apart either way.
  Float64 fits whose u·κ′ lies in [2^−18, 0.35) are refused though 'svd is
  accurate there: the wide trio a, b, a + b + ε·z at ε = 2^−12 to 2^−18
  has exact u·κ′ 1.9e-5 to 0.078 (the check prints it to 10 digits), and,
  measured once against a library built without the check, the 'svd fit is
  within 1.1e-11 to 1.9e-8 of the exact ridge solve. The test pins only the
  refusal and the u·κ′ range: no test-only entry point runs the unchecked
  solve.
  For 'svd-qr the free detector |X̃b|/|Db| from the residual check does not
  separate (exactly collinear float32 X reaches u/q 3.7e-5, x₃ = x₁ + x₂ +
  2^−10·z reaches 1.3e-5). Cost with every acceptance proven (r6),
  float32 'qr, RTX 3090 Ti shared, medians of 5 after a warm-up: "check"
  is `equilibrated_condition` alone, timed in a local gtest after a device
  sync; "fit" is the whole fit with the check, timed the same way; the r5
  columns are cee6469 timed in the same session. x_j = f + s·z_j is the
  correlated family:

  | shape | check | fit | path | r5 check | r5 fit | r5 path |
  |---|---|---|---|---|---|---|
  | 1e7×2 | 1.5 ms | | certified | 1.4 ms | | certified |
  | 1e7×10 | 4.4 ms | | certified | 4.7 ms | | certified |
  | 1e6×2 | 0.67 ms | 8.3 ms | certified | 0.67 ms | 8.1 ms | certified |
  | 1e6×10 | 0.96 ms | 17.3 ms | certified | 1.0 ms | 17.4 ms | certified |
  | 1e5×10 | 0.51 ms | 2.7 ms | certified | 0.53 ms | 2.6 ms | certified |
  | 1e6×100 Gaussian | 8.9 ms | 154.1 ms | certified | 8.9 ms | 154.3 ms | certified |
  | 1e6×100, s = 0.01 | 74.9 ms | 220.6 ms | exact | 221.9 ms | 367.9 ms | Ritz, 99 vectors |
  | 1e6×100, s = 0.03 | 75.2 ms | 220.3 ms | exact | 222.0 ms | 367.8 ms | Ritz, 99 vectors |
  | 1e6×100, s = 0.05 | 8.8 ms | 154.8 ms | enclosed | 10.2 ms | 177.9 ms | enclosed |
  | 2e5×1000 | 70.2 ms | 390.6 ms | certified | 97.8 ms | 388.9 ms | certified |
  | 1e6×10 one-hot, 9 of 10 levels, intercept | 0.91 ms | 16.3 ms | certified | 2.4 ms | 16.3 ms | certified |
  | 1e6×10 one-hot, all 10 levels, intercept | 2.1 ms | 4.9 ms | Ritz, refused | 5.3 ms | 4.9 ms | Ritz, refused |

  The fit at 1e7 rows fails in cuSOLVER at r5 and r6 alike, with or
  without the check, so those rows have no fit time. The check's share of
  the fit is check/(fit − check): 51% at s = 0.01 and 0.03 (r5: 152%),
  22% at 2e5×1000 (#140 stays open, path unchanged), 9% or less elsewhere
  at 1e6 rows (8.8% at 1e6×2) but for the refused all-levels one-hot
  (75%, a fit that stops at the check); 1e7×10 (#146) is unchanged at 4.4 ms. s = 0.01 and 0.03
  moved from Ritz to exact and got three times cheaper: the batched
  float64 Gram costs 75 ms at 1e6×100 against 312 ms for r5's blocked
  `Dsyrk`, so the plan now prices a 99-vector pass (216 ms) above it.
  Before the refit those shapes took the Ritz window and the block bound
  certified them (231 ms, same κ′). The proven ε_G at d = 100 is about
  1.5e-3 (1.5e-5 of the trace), above λ_min there, so no certificate or enclosure
  exists. r4's measurements: at 1e6×100 the stages were moments 2.3,
  blocked Gram 4.0, `Ssyevd` 1.2. At d ≤ 16 the Gram is one shared-memory
  pass over X (`block_gram.cu`), 1.9 ms at 1e7×10 against 4.5 ms for the
  strided `Sgemm`; 1e7×10 misses the 10% bar because the moments are a
  float64 pass over X (2.3 ms, the card's float64 rate is 1/64 of
  float32). At 2e5×1000 and 8000×2000 (#140) `Ssyevd` with vectors, the
  enclosure (16.4 ms at d = 1000) and the Gram dominate. The cost model
  (`ritz.cpp`) decides only between Ritz and exact, both of which prove
  their acceptance, so its error moves cost, never a decision. The exact
  row is refitted at r6 to the batched Gram with the path forced; the
  Ritz and enclosure rows are r5's:

  | path | model | shape | measured | model |
  |---|---|---|---|---|
  | exact | 3.9·n + 0.0049·n·d² + 74·d² + 1.8e6 ns | 1e7×10 | 48.7 ms | −6.2% |
  | | | 1e6×10 | 5.5 ms | +11.9% |
  | | | 1e6×30 | 10.1 ms | +0.9% |
  | | | 1e6×100 | 75.2 ms | −26.3% |
  | | | 1e5×100 | 13.4 ms | −41.4% |
  | | | 1e5×30 | 2.6 ms | +5.3% |
  | | | 1e6×300 | 417.3 ms | +8.6% |
  | | | 2e4×1000 | 170.4 ms | +2.0% |
  | | | 2e5×1000 | 875.1 ms | +20.7% |
  | Ritz, v vectors | v·(0.0208·n·d + 0.077·d² + 98000) ns | 1e6×100, v = 2 | 4.64 ms | −6.1% |
  | | | 1e6×100, v = 9 | 19.3 ms | +1.4% |
  | | | 1e6×100, v = 33 | 69.5 ms | +3.5% |
  | | | 1e6×20, v = 9 | 4.62 ms | +0.1% |
  | | | 8000×2000, v = 9 | 6.65 ms | 0.0% |
  | | | 2e5×1000, v = 9 | 38.7 ms | +0.8% |
  | enclosure | 0.0085·d³ + 11.3·d² + 126000 ns | d = 10 | 0.128 ms | −0.7% |
  | | | d = 100 | 0.243 ms | +1.9% |
  | | | d = 1000 | 20.6 ms | −3.3% |
  | | | d = 2000 | 111.4 ms | +1.7% |

  The exact path is bound by the float64 Gram at d ≤ 300 (n·d² flops at
  the card's float64 rate) and by `Dsyevd` with vectors at d ≥ 1000
  (the d² term stands in for it over the fitted range).
- **L2-k, float32 'eig on a Gram singular to the dtype (L3r, #111).**
  Breast-cancer (569×29, texture-mean on raw X, column sds 0.0026 to 569,
  intercept): XᵀWX has λ_max 2.5e8 and λ_min 4.0e-4, u·κ₀ = 3.8e4, and 19 of
  its 29 eigenvalues lie below u·λ_max ≈ 15. No other real case (diabetes,
  mtcars, wine, raw or standardised, either weighting) has any. On the ridge
  path α_k = Σw·λ_max·10^(−3k/5), float32 'eig is 4.1e-4 to 2.6e-3 off the
  exact solve relative to max|c*|, 15 to 880 times u·κ_α; 'svd is 1.4e-7 to
  7.0e-7. Entries below are error/(u·κ_α), each row of X, y and w repeated
  r times and α scaled by r, so the exact solve and κ_α are unchanged:

  | fit | r = 1 | r = 2 | r = 4 | r = 8 |
  |---|---|---|---|---|
  | 'eig k = 1 | 682 | 680 | 92 | 97 |
  | 'eig k = 3 | 211 | 211 | 29 | 30 |
  | 'eig k = 5 | 15.6 | 15.6 | 2.1 | 2.2 |
  | 'eig k = 1, weights 1–4 | 882 | 72 | 854 | 98 |
  | 'svd, any k | 0.23 | 0.49 | 0.27 | 0.80 |

  The error does not grow with the row count. Swept over α/λ_max from 1e-4
  to 1e4, 'eig stays at 3.1e-3 to 4.5e-5 while 'svd stays at 3.3e-7 to
  1.1e-7; at α = 1e4·λ_max, where κ_α = 1.000, 'eig is 4.5e-5 (750·u) off and
  'svd 1.1e-7. Below α = 1e-6·λ_max 'eig is refused. Reversing the rows leaves
  'eig at 1.81e-3. Standardised X (κ_α ≤ 15), float64 and 'svd are within
  u·κ_α. Python cuML 26.08 `Ridge(solver='eig')` on the same float32 rows
  matches rkt-cuml's error to three digits at every k in both weightings
  (4.08e-4 against 4.08e-4 at k = 1, 2.59e-3 against 2.59e-3 at weighted
  k = 5); its 'svd is 2.3e-7 to 8.4e-7. The likely mechanism, unverified:
  `ridgeEig` forms U = XVΣ⁻¹ from float32 eigenpairs of XᵀX, so rounding in
  Xv_j on the noise-floor eigenpairs is not damped by σ_j.
  **L3r-a (decision).** Disclosed, behaviour unchanged: the Scribble says
  'auto and 'eig can lose accuracy whatever α is when XᵀWX has eigenvalues
  below u·λ_max (u·κ₀ ≥ 1), as in Python cuML, and that 'svd does not. R2
  bounds every fit. Where u·κ₀ ≥ 1, by the certified lower bound on κ₀
  over the varying columns (the inner pair of `eigen-bracket`), a float32
  'auto or 'eig fit is held to two measured envelopes, not guarantees:
  R1 at 2¹⁰·u·κ_α·max|c*| in place of 128·u·κ_α·max|c*| (8 times R1, above
  the worst error/(u·κ_α) of 882 in the table), and R3 at 2¹⁰·u·κ_α in place
  of 64·u·κ_α (16 times R3, above the worst 11.58 times below). 'svd and
  float64 keep R1 at 128 and R3 at 64. Measured on the breast-cancer ridge
  path, each law's error over its normal bound (R1 over the 2¹⁰ envelope),
  raw X, float32 'eig:

  | law, weighting | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 |
  |---|---|---|---|---|---|
  | R3, unweighted | 9.15 | 6.02 | 1.91 | 0.49 | 0.13 |
  | R3, weighted | 11.58 | 7.45 | 2.15 | 0.55 | 0.15 |
  | R1 / 2¹⁰, unweighted | 0.67 | 0.57 | 0.21 | 0.054 | 0.015 |
  | R1 / 2¹⁰, weighted | 0.86 | 0.75 | 0.23 | 0.061 | 0.017 |

  R2 is at most 0.024 of its bound there, and every 'svd law, raw or
  standardised, at most 0.073.
  This keeps the Python twins bitwise and needs no threshold; refusing
  float32 'eig past u·κ₀ ≥ 1 by its own eigenvalues, or routing float32
  'auto to 'svd (which breaks parity with cuML's defaults, Q-L4), are the
  owner's alternatives, and float64 refinement (#107) is the systemic fix.

## Decisions recorded in leg L3 (#89)

Probed on the 3090 Ti (libcuml 26.8.0, Python cuML 26.08.00, sklearn
1.8.0); the spec's findings F1–F21 are summarised where they bind.

- **L3-a.** `cdFit` minimises (1/2Σw)Σw(y − b₀ − x·b)² + αρ‖b‖₁ +
  ½α(1−ρ)‖b‖² (F1: 2.4e-14 against a high-precision host CD over 216
  configurations). The L1 term scales as 2^(s+t) and the L2 term as 4^s
  under X·2^s, y·2^t, and `cdFit` takes (α, ρ), so α′ and ρ′ are exact only
  with t = s. Every kept column and y are staged at one exponent
  s = min(max_j e_j, s_hi), e_j being L1's capped exponent, with
  s_hi = min(min_j c_j, ⌊(E−6−β)/2⌋ − p, ⌊(E−6−β−p−q)/2⌋, E−4−β−q)
  (E the dtype's max_exponent, β = bit_width(m), p and q the ilogb of the
  largest |x| and |y|; `cd_staging.cpp`). α′ = (T)(α·4^s) from double;
  coefficients need no shift and the intercept is b′₀·2^−s. Every kept
  column's staged spread is at least 2^−4, so `cd.cuh:68`'s 1e-5 cut never
  fires (F4: X·1e-4 at 100 rows gives rel 1.0 raw, 2.3e-4 staged), and
  within [e_max − 4, s_hi] the fit is raw `cdFit`'s bit for bit (F3: 108/144;
  the misses are raw fits under the cut). The column cap min_j c_j is never
  the binding one, since c_j − (a) = 62 (float32) or 510 (float64) for the
  widest column. A y on its own exponent (F6) removes the absolute stop but
  puts the L2 term off by up to 6.9e-4. α′·m > 2^(E−1) is refused (V14):
  cap (a) keeps `cdFit`'s Σw̃(x′ − x̄′)² ≤ Σw̃x′² < 2^(E−4), so its denominator
  Σx′² + α′(1−ρ)m stays below 2^(E−4) + 2^(E−1)(1 + 2u), and ρα′m, the soft
  threshold (which only shrinks |x′ᵀr′|) and the quotient stay finite. Only
  "α′·m finite" (round 0) let that sum reach inf and return a coefficient 0
  with no refusal (f32 columns 2^58 apart, α within 1e-4 of the old bound).
  V12 (m > 2³¹ − 1) is defensive: `require_index` already refuses
  n·d > 2³¹ − 1, so the public path cannot reach it; a gtest calls it.
- **L3-b.** `cd.cuh:271` stops when every coefficient is under tol in the
  caller's units, after one epoch (F5: rel 0.12 to 2.08 at X·1e5). The shim
  refuses such a stop when K = max_j v_j/(max|b|·D_j) exceeds B + A, with
  v_j the subgradient violation, D_j = max(σ_j² + λ₂, σ_jΣ_kσ_k),
  λ₂ = α(1−ρ), B = tol rounded to the dtype and
  A = u√n_iter·(2 + √m·σ_y·max_j(σ_j/D_j)/max|b|)
  (L3-m, round 1). A relative stop has v_j ≤ tol·max|b|·σ_jΣ_{k≠j}σ_k, so
  K < B (F10: 3372 relative stops per dtype, K/tol ≤ 0.63; in float32
  rounding puts 128 of 444 over tol, at most 0.085 of A, F11); where λ₂
  dominates, v_j/(σ_j² + λ₂) is the move the next update of j would make,
  and K ≤ tol is the relative test applied one step ahead. Below λ₂ = σ_jΣ_{k≠j}σ_k this is round 0's check,
  K_old = max_j v_j/(σ_jσ_y) against tol·max|b|Σσ/σ_y, which refused every
  ridge-heavy one-epoch stop (α(1−ρ) ≫ σ²) however accurate: 200×7,
  corr 0.9, α 1e4 and 1e6 are 4.9e-4 and 4.9e-6 of max|c*| off after one
  epoch. A's √m stays on the gradient term only: near α_max the rounding in
  K reaches 30.8·u√n·σ_y·max(σ_j/D_j)/max|b| in float64 at m = 1e6 (28.4 at
  1e4), while the coefficient term needs under 1. F12 still refuses 72/72
  bad absolute stops (err > 1e-2) in both dtypes, and of 13 large-α
  (1e4, 1e6) stops off by more than tol, 13 in both dtypes since L3-o
  (round 1 missed two in float32, at tol 1e-7 with errors 2.2e-7 and
  1.5e-6 of max|c*|: there A/tol was 17 and 15.8, so V16b now refuses them).
  An absolute stop with A > B and K > max(B, tol) is refused (V16b; L3-o,
  amended in rounds 3 and 4), after V16: there K ≤ B + A cannot tell a
  stop within tol from one many times past it. Under a heavy L2 penalty A ≈ u√m/corr(x, y), so a
  weak signal on many rows puts it past the default tol (H2: 2^18 × 4
  float32, corr(x, y) 1e-4, α 30, ρ 0 was accepted after one epoch 5.8%
  off, K 0.058; 2^15 rows with y pure noise, α 1500, 2.1e-3 off, K 1.7e-3).
  A lower tol makes CD stop on its relative test, which needs no check
  (that fit at tol 1e-7: 4 epochs, 2.4e-7 off). K itself is computed in
  double (double residuals, exact product sums, `kkt_of` in long double),
  so in float32 A, built from float32's u, bounds what CD can reach, not
  K's own error: a float32 stop with K ≤ B has passed the check. In
  float64 A is built from the check's own u, so that argument does not
  hold there and float64 rests on measurement: 2^16 × 4, lasso with
  intercept, at α_max·(1 − ε) for ε 1e-11, 1e-12, 3e-13 and 1e-13,
  against an exact-rational oracle and an exact K, has A/B from 1.6 to
  161; round 2 refused all four, and the amendment accepts them at n-iter
  1, 8.3e-6, 8.3e-5, 2.8e-4 and 8.3e-4 of max|b*| off (exact K ≤ 2.1e-4),
  with the shim's K far closer to the exact K than A (2.82e-5 against
  2.09e-5 at ε 1e-12, where A is 0.016). Round 2 refused every
  A > B, and so refused float32 stops far inside tol on ordinary data
  (2^20 rows of one column with σ 2e4 at 0.5·α_max: K 1.3e-7, A 1.2e-3;
  2^17 × 3 in units 1, 30 and 1000 at 0.1·α_max: K 3e-8, A 1.1e-2, 2.8e-8
  off, where the advised tol 1e-7 fit was 3.2e-7 off).
  What V16b refuses that V16 accepted: no law-grid or twin fit (the law
  grid makes no absolute stop); none of F10's 866 accepted large-α
  absolute stops; near α_max (1000 × 10, α_max·(1 − 2⁻¹², 1 − 2⁻²⁰, 1)),
  23 of 44 float32 absolute stops, every one more than tol off (19 at
  1 − 2⁻²⁰, 1.1% to 15%; 4 at α_max), and 5 of 49 float64 ones, all at
  α_max itself with max|b| ≤ 1.9e-15, the rounding of an exact 0. Of
  round 2's refusals the amendment accepts float32's 15 at 1 − 2⁻¹² (within
  tol, errors ≤ 5e-4) and one at 1 − 2⁻²⁰ (numpy model: K 0.68·tol,
  0.66% off), and float64's 4 at α_max with K = 0 and max|b| ≤ 4.4e-16,
  and at 2^16 × 4 the four float64 stops at α_max·(1 − ε) for ε 1e-11 to
  1e-13 above. On the shim, float32 rounding, the cost L3-o accepts,
  is F5 at 0.99999·α_max (2^16 × 8, correlation 0.99): accepted 1.14e-3
  off with K 1.4e-4, and its tol 1e-7 refit gives the same coefficients.
  F12 is unchanged (72/72 and 13/13 in both dtypes).
  The round-2 review's bad-stop grid (9 configurations × 2 dtypes,
  2^16 to 2^20 rows) accepts 24 one-epoch absolute stops per dtype, none
  with K > B (largest K 7.3e-4 in float32, 5.9e-4 in float64); float32
  refuses 2 by V16b (K 5.9e-3 and 2.0e-3, 0.59% and 0.20% off) and 6 by
  V16, where round 2 refused 24 by V16b. One accepted float32 stop is more
  than tol off: 0.99999·α_max at correlation 0.999, K 3.7e-4, 2.2e-3 off,
  which a lower tol returns unchanged.
  What it promises: a fit returned before max-iter meets the elastic-net
  optimality conditions to within what the relative test allows, as the
  `elastic-net-fit` entry says (within tol of a stop the relative test
  would accept). What it does not: the coefficients' error, bounded only
  by ‖b − b*‖₂ ≤ K·max|b|·‖D‖₂/(λ_min + λ₂) for K computed exactly, λ_min
  the least eigenvalue of XᵀWX/Σw on the centred columns (F14; 7.9e-2 of
  max|b| at correlation 0.99 is sound under it); fits at max-iter (L3-e);
  and, as for ridge (L2-k), fits where u(λ_max + λ₂)/(λ_min + λ₂) ≥ 1.
- **L3-p, the zero fit at alpha-max (#109).** Before CD the shim computes
  the zero vector's KKT residual R̂ = maxⱼ|Ĉⱼ|/Ŵ − α′ρ, Ĉⱼ = x′ⱼᵀW(y′ − ȳ′)
  in the staged coordinates of V16 (`residual_moments` at b = 0, so the
  residual r is the centred y′ exactly as summed), α′ = α·4^s in double and
  ρ the l1-ratio as given. When every column j has
  |Ĉⱼ|/Ŵ − α′ρ ≤ γ_k·σ̂ⱼσ̂_y + 2u_T·α′ρ, each column held to its own
  spread (#109 r1: the maximum of the left side against the maximum
  σ̂ⱼσ̂_y let a wide column's allowance zero a narrow binding column), it
  returns
  b = 0, the intercept ȳ (v̄ + ρ_y, unstaged and rounded once to the dtype)
  and n-iter 1, the epoch cdFit reports for a zero fit; it does not call
  cdFit. The allowance is the residual's own error bound, in double's u:
  - each term wᵢvᵢrᵢ is 6 roundings off its exact value (v = (x′ − v̄) − ρ
    and r the same for y, two each; w·v; the product), and `column_reduce`
    adds it in h = 256 + 3 + ⌈chunks/256⌉ + 8 more (a lane's 256 rows of a
    2048-row chunk, the 8-lane tree, a fold thread's chunks, the 256-thread
    tree; `column_sum_roundings`), so |Ĉⱼ − Cⱼ| ≤ γ_(h+6)·Σw|vr| ≤
    γ_(h+6)·W·σⱼσ_y by Cauchy–Schwarz;
  - Ŵ is a sum of the same depth, so |Ĉⱼ/Ŵ − Cⱼ/W| ≤ γ_(3h+7)·σⱼσ_y, since
    |Cⱼ|/W ≤ σⱼσ_y;
  - σ̂ⱼσ̂_y, from the same sums, is within γ_(2h+6) of σⱼσ_y, so the
    computed bound is γ_(5h+13)·σ̂ⱼσ̂_y; one more rounding covers the
    second-order W·δⱼδ_y the centring's constant error leaves, so k = 5h + 14
    (1354 up to 2¹⁹ rows, γ_k = 1.5·10⁻¹³);
  - 2u_T·α′ρ is α's and ρ's rounding into the dtype the solve runs in (and,
    in float64, the host's long-double products).
  So column j's allowance is c·u·σⱼσ_y with c = k: the error of a sum is
  relative to Σ|terms|, not to |Σ terms|, so no constant c makes it
  c·u·λ_max; against column j's own |Cⱼ|/W, c is k/|corr(xⱼ, y)|. Against
  the widest column's σσ_y instead, a column of spread 2⁻²⁰ and correlation
  0.9 beside an orthogonal column of spread 1 (float64, 1000 rows) was
  zeroed at α = λ_max·(1 − 1.48·10⁻⁷), where the lasso coefficient is
  0.1397 (`elastic-net-alpha-max-test`). One double ulp below λ_max moves
  ρ·λ_max by at most 2u·ρ·λ_max ≤ 2u·σⱼσ_y of the binding column j, inside
  its allowance. On wine
  (alcohol on the other 12 columns, raw X), λ_max, glmnet's value
  163.64265023355625, one ulp either side and 2·λ_max return zeros in both
  dtypes, lasso and l1-ratio 1/2 (`elastic-net-alpha-max-test`; at 0c590cc
  the float64 λ_max and glmnet's value were refused by V16b at any tol); the
  test holds those zero fits' intercept `equal?` to the exact ȳ correctly
  rounded to the dtype, which on wine is stronger than the documented
  bound (ȳ to within its centring error ε̄_y). The
  pass costs one more column-moments pass per fit (L3-d's 10 ms at
  1e6 × 100 float32). CD's inputs are not touched: over the elastic-net
  twin, real-data and glmnet suites (3268 requests) every fit CD still runs
  is `equal?` before and after (3246, coefficients, intercept and n-iter),
  and the 36 refusals are the same. The 18 fits that were already zeros
  (unweighted, α above alpha-max) keep their coefficients and n-iter but
  take ȳ from v̄ + ρ_y, rounded once, instead of cuML's mean accumulated
  in the dtype: one ulp in all 18 (wine float64 13.000617977528087 to
  13.00061797752809, float32 13.000618934631348 to 13.000617980957031).
  V16b keeps "lower tol below the largest coefficient" while its
  allowance A < 1. From A ≥ 1 rounding alone moves the coefficients by
  their own size. Whether a lower tol can still help depends on where the
  exact coefficients are. Near alpha-max only the columns that can be
  active at α move off 0: those with |Ĉₖ|/Ŵ ≥ α′ρ, or within their own
  allowance of the largest (so every column tied with the one that sets
  alpha-max). Each one's gradient Ĉₖ/Ŵ − κₖb′ₖ is off by the solve's
  rounding in that column's own terms, with κₖ = max(σₖ² + α′(1 − ρ),
  σₖΣσ) its KKT curvature. κₖ grows with σₖ, so the largest of those
  roundings is the widest active column j's (`zero_fit`'s σⱼ, σ_y and κⱼ),
  whatever the column order: over n epochs
  u√n·(2·max|b′|·κⱼ + √rows·σ_y·σⱼ) (`alpha_rounding`), the coefficient's
  two roundings through κⱼ and the column's √rows-term dot product. With
  the σ = 1 column given the binding one's cross, the band is σ = 1's in
  either order (`cd_zero_fit_test`; at 5938ec8 the first tied column set
  it, so the order chose the advice). A's
  gradient term is √rows·σ_y·maxₖ σₖ/κₖ instead, a maximum over every
  column, which with ρ < 1 and a narrow binding column beside a wide one
  (σ 2⁻¹⁰ and 1, ρ = 0.01) is about 80 times column j's own and called a
  fit near that was 10 times farther below alpha-max than the band
  (`cd_zero_fit_test`). When (α_max − α)·ρ, alpha-max's distance in the
  gradient's units, is within that band, that is (α_max − α)/α_max ≤
  u√n·(2·max|b′|·κⱼ + √rows·σ_y·σⱼ)/(ρ·α′_max), the exact coefficients are
  themselves under the rounding, so no tol resolves them: the refusal names α and alpha-max, raise α to it or lower
  it (or, in float32, fit in float64). Otherwise, and when ρ = 0, the exact
  coefficients are larger than the rounding, and an early absolute stop is
  what left them under it, so a lower tol can still grow them: the refusal
  says the coefficients are under the dtype's rounding of the solve and
  advises a lower tol or a lower alpha.
- **L3-c.** α = 0 runs CD, as Python cuML and sklearn do (F17: 7.7e-15
  against lstsq at tol 1e-14).
- **L3-d.** K is computed only when n-iter < max-iter and
  0 < max|b′| < tol′, the only stops the absolute test makes. It costs one
  device pass for the column moments: about 10 ms at 1e6 × 100 float32
  (35 against 25 ms for the unchecked one-epoch fit).
- **L3-e.** At max-iter, n-iter = max-iter is reported; no refusal and no
  warning (Python is silent; K catches only 18/27 bad cutoffs, F13).
- **L3-f.** No `#:random-state`: `initShuffle` reseeds the generator with 0
  (`shuffle.h:18`), so `'random` is one fixed order and `srand` changes
  nothing (F7). L5 should re-probe SGD, which has the same pattern.
- **L3-g.** `cdFit`'s Σw is not deterministic (F8: 2–6 distinct results at
  50000 rows), so the shim centres with L1-e's weighted means, scales each
  row by √(w′·m/W′) and calls `cdFit` unweighted without an intercept (F9:
  1 distinct result, 2.8e-7 / 4.9e-16 against weighted `cdFit`). The
  intercept is (ȳ′ − Σ_j v̄′_j b′_j)·2^−s in double, rounded once. Python
  parity for weighted fits holds on dyadic fixtures only (E11).
- **L3-h.** Two result structs, `lasso-result` and `elastic-net-result`,
  each (coef intercept n-iter), with their predicts generated by one
  `define-cd-result`; one C job, lasso passing l1-ratio 1.
- **L3-i.** NaN, ±inf, α < 0, l1-ratio ∉ [0, 1], tol < 0 and
  max-iter ∉ [1, 2³¹−1] are refused; tol 0 and α 0 are accepted.
- **L3-j.** Python cuML's quasi-Newton solver is not bound; it can come as
  `#:solver` after L4's QN core.
- **L3-k.** n-iter is 0 when nothing was solved (constant y or no varying
  column).
- **L3-l.** A column more than 4 bits too narrow to stage beside the others
  and y is refused (V13), where raw cuML would zero it silently.
- **L3-n.** What the `elastic-net-fit` entry leaves out: `'random` has no
  random state because cuML seeds the shuffle itself (L3-f); the error
  bound's looseness on correlated columns is L3-b's 8% of the largest
  coefficient at correlation 0.99; a fit at max-iter does not warn (L3-e);
  `random_state`, `positive`, `precompute` and `warm_start` are not offered,
  nor is the quasi-Newton solver (L3-j); fits repeat bit for bit and X, y and
  sample-weight are not modified, as for `linear-regression-fit` (E6).

## Decisions recorded in leg L4 (#90): logistic regression (QN)

Probed on the 3090 Ti (libcuml 26.8.0, Python cuML 26.08.00, sklearn
1.8.0); the probes and the check study (p4, 2154 fits) are in the leg's
scratch, the source is `cpp/src/glm/qn/`.

### Findings

- **F1 parity.** Raw `qnFit`, called in X's layout with Python's
  parameters, equals Python `LogisticRegression` bit for bit in coef,
  intercept and n_iter, and `qnDecisionFunction`/`qnPredict` equal its
  `decision_function`/`predict` (12/12: f32/f64 × k 2, 3, 5 × intercept on
  and off). Row- and column-major decisions differ in the last float32 bits.
- **F2 objective.** With `penalty_normalized`, `qnFit` minimises
  (1/N)Σl + (ρ/(C·N))‖W‖₁ + ((1−ρ)/(2C·N))‖W‖², sklearn's
  C·Σl + ρ‖W‖₁ + (1−ρ)/2‖W‖² divided by C·N; the intercept is never
  penalised. Against a float64 L-BFGS-B oracle at tol 1e-10 (400×5): cuML
  ≤ 2.9e-9 (l2, none), ≤ 2.2e-8 (l1, elastic net); sklearn ≤ 5e-8.
- **F3 binary weights.** The loss is divided by Σw and the gradient by N:
  weights ×8 put the coefficients 0.13–0.45 off (l2), 0.03–0.26 (l1);
  U(0.5, 1.5) weights 1.8e-4–3.2e-3; all weights 2 against C×2: 5.3e-3,
  n_iter 16 against 9.
- **F4 softmax weights.** `Softmax::getLossAndDZ` ignores the weights: k = 3
  weighted fits are the unweighted fit bit for bit, 3–6e-2 off the weighted
  optimum. Superseded by #124 (close-out B2): the shim's own weighted
  softmax reads them.
- **F5 gauge.** Softmax intercepts (always) and coefficients (l1, none) are
  fixed only up to a shift common to the classes: Σb = −0.44 (cuML) against
  0 (oracle, sklearn); centred intercepts agree to 5e-7.
- **F6 scale.** The stop is not scale-invariant (X·2^a, C rescaled to the
  same problem): float32 l2 rel 6e-5 at a = 0, 0.2 at a = −10 (silent),
  6e-3 at 10, 1–2 at ±20 and ±30 after 2 iterations (a silent line-search
  failure); float64 6e-3 at 20, 2 at 30.
- **F7 stops.** `check_convergence` stops on ‖g‖∞ ≤ tol·max(f, tol) or on
  |f₋₁₀ − f| ≤ 0.01·tol·max(f, tol); for l1 g is the smooth part's gradient,
  so OWL-QN stops almost only on change or line search; a line-search
  failure is a silent stop; at max_iter n_iter = max_iter with a log line
  only. Of 1052 full p4 fits at tol 1e-4: 288 gradient, 548 change, 7
  line-search failures, 8 line-search advances, 2 at max_iter.
- **F8 constants.** Absolute line-search cuts (min step 1e-20, max 1e20),
  ftol = 1e-3·tol, the update skipped when sᵀy ≤ ε·yᵀy, `log_sigmoid` as
  log(1 + exp).
- **F9 check study.** p4: dtype × staging × tol {1e-4, 1e-6} × max_iter
  {1, 3, 10, 1000} × (200, 4), (2000, 10), (20000, 20) × k {2, 4} × 6
  penalties × separation {0.5, 2} × plain or 2^[−3..3] columns. Full runs
  have K/max(F, tol) ≤ 4.6e-3 (f32), 3.8e-3 (f64) at tol 1e-4 and ≤ 1.5e-3,
  3.6e-3 at tol 1e-6. Bad cutoffs (max_iter < 1000, coefficient error
  > 1e-2): 366 f32, 437 f64, K/F ≥ 7.2e-4, first percentile 5.5e-3; the
  bound 64·τ catches 360/366 and 430/437.
- **F10 staging.** Staging the narrowest or the widest column hurts mixed
  scales: 2^[−3..3] columns at tol 1e-4, e max 5.9e-3 (none), 7.2e-2
  (narrow), 2.3e-2 (wide) in float32.
- **F11 separation.** Separable data without a penalty stops on the
  gradient as F → 0: 200×3, n_iter 35–36, max|coef| ≈ 1106, accuracy 1;
  the check (L4-f) passes all 84 separable p4 fits.
- **F12 repeat.** `atomicAdd` reductions: n ≤ 1000 repeat (8/8, one f32 k=6
  case 2 distinct at rel 2e-6); 2000 rows: f32 rel up to 5e-4, f64 1e-14;
  from 5e4 rows every run differs.
- **F13 edges (Python).** One class is a ValueError; a zero-weight class
  stays in `classes_` (binary: intercept 27.6); float labels 1.5 are
  "Unknown label type: continuous"; C = 0 ZeroDivisionError, C = −1
  garbage, C = inf no penalty, C or l1_ratio NaN zeros; tol ≤ 0 or NaN runs
  to 1000; max_iter 0 and linesearch_max_iter ≤ 0 zeros; `lbfgs_memory` 0
  segfaults, −1 throws; a negative class weight gives intercept 6.9e307;
  negative sample weights zeros; a constant column with an intercept gets
  −7.6e-5; zero-weight rows against deleted rows rel 2.3e-17.
- **F14 apply.** Binary `predict_proba` is float64 with p0 = 1 − p1;
  multiclass is a max-subtracted softmax in X's dtype; `predict_log_proba`
  is log(proba). |Σp − 1| ≤ 2.4e-7 (f32, k = 7); argmax takes the first
  index on ties; binary z = 0 and NaN are class 0.

### Step 0 (implementation)

- **Median staging (L4-a), p4 rerun.** 2880 fits, f32/f64 × the p4 sizes ×
  k 2, 4 × 6 penalties × separation × plain or 2^[−3..3] columns, staging
  `none` and `median`, at offsets X·2^a, a ∈ {0, ±10, ±20}, the penalty
  rescaled to the same problem. Mixed scales: every a = 0 case has its
  median spread inside [2⁻⁸, 2⁸), so median is none, bit for bit. Offsets:
  median brings every fit back to a = 0's error (f32 plain max e 3.5e-3,
  K/B ≤ 0.46) where none reaches e 566 and K/B 106.
- **Raw breast-cancer (L4-p).** Column spreads 0.00264 to 569 (2^17 apart),
  median 0.0727, inside the window, so s = 0. Accuracy at the defaults
  equals sklearn's (545/569), but K/B is 12.8 (f64) and 17.3 (f32) at
  max_iter 1000, 2.4–7.8 at convergence, 2.5–2.6 at tol 1e-3; l1 and elastic
  net 1.5–20. Ruled: refused (R2), with the soundness test below.
- **Class-weight mappings (L4-r), Python cuML 26.08.** A class missing from
  the mapping weighs 1 (`{1: 2}` is `{0: 1, 1: 2}` bit for bit); a key that
  is not a class is ignored when every class has a weight; Python raises
  only when some class is missing and some key is not a class, and so does
  `logistic-regression-fit` (#20, "class-weight: classes (...) are not in
  class-weight").

### Decisions

- **L4-a staging.** One shared exponent s from the median spread σ_j
  (weighted RMS over the counted rows, centred with an intercept) of the
  kept columns: s = 0 inside [2⁻⁸, 2⁸), else −⌊log₂ M⌋, capped so the
  largest |x| stays in range. X′ = X·2ˢ, l1′ = l1·2ˢ, l2′ = l2·4ˢ is the same
  problem; coefficients are unstaged by 2ˢ. A copy is made only when s ≠ 0
  or rows are compacted, so ordinary data is Python's input bit for bit.
- **L4-b weights.** Class weights fold into w; zero-weight rows are
  compacted (m rows remain); w̃ = w·m/W with W = Σw in double; the
  penalties are ρ·m/(C·W) and (1−ρ)·m/(C·W) with `penalty-normalized`. The
  fit minimises sklearn's C·Σwl + ρ‖W‖₁ + (1−ρ)/2‖W‖², Python cuML's
  objective whenever Σw = N. Scaling every weight by 2ᵃ is scaling C by 2ᵃ
  (E6, ruled).
- **L4-c.** With 3 or more classes the effective weights must be equal on
  every row of positive weight (#23); equal weights fold to unweighted.
  Superseded by #124 (close-out B2): unequal weights are fitted.
- **L4-d labels.** Integral device vectors (int32, int64, float32, float64)
  or host lists of reals, strings or symbols, encoded to sorted codes;
  predict gives y's kind back. Host reals are made exact integers once,
  after the integrality test, and one code table serves fit, predict and
  score; `classes` are flonums when any label is (numpy's unification:
  each label goes through float64 first), exact integers otherwise.
  Non-finite device labels are refused as non-integral (#17).
- **L4-e.** A class of zero total weight is refused (#22).
- **L4-f check.** After the solve, in double: K = max(|∂F/∂b|∞,
  max_jc |pg_jc|/σ_j), F the normalised objective, pg its (pseudo-)gradient;
  refused when K > 64·τ·max(F, τ), τ = max(tol, 10⁻⁴), or the solution is not
  finite. One pass over X. A garbage gate, not an accuracy promise: it bounds
  only the first-order residual, and nearly collinear columns leave accepted
  coefficients far from the optimum. Measured (r0 probe q4, n 2000, columns
  a, a + 1e-3·e, b, f64): `'none` accepted with coef (1.48 1.48) against
  (−87.2 90.1) at tol 1e-12, gap 0.98; l2 C 100 accepted, gap 0.21; with
  a + 1e-4·e, Python cuML's point (ours, unweighted, s = 0) is accepted at
  gap 1.00 to the f64 oracle, max|Δz| 0.51.
- **L4-f doc.** The reference says only that the check bounds the first-order
  residual; the bound itself (64·max(tol, 10⁻⁴) relative to the objective, in
  the columns' scale) and what it catches (iteration cutoffs, solver collapse)
  live here. Further fit facts kept out of the reference: without
  `penalty-normalized` the penalty is multiplied by the row count, as in Python
  cuML; `'balanced` weighs class c by W/(k·W_c), and a class missing from a
  class-weight hash weighs 1; with 3 or more classes the weights must be equal
  on every row (#23; lifted by #124); defaults are Python cuML's (scikit-learn's max-iter is 100);
  "large fits" in the reference means more than a few hundred rows (L4-h).
- **L4-f′.** No warm restarts in L4.
- **L4-g.** At max-iter n-iter = max-iter and the check decides.
- **L4-h.** Bitwise twins only at n ≤ 200; non-repeatability above a few
  hundred rows is documented.
- **L4-i.** Probabilities in X's dtype for every k; binary p₁ = σ(z),
  p₀ = 1 − p₁; log-proba as a stable log-sigmoid or log-softmax.
- **L4-j.** `#:C`. **L4-k.** `'none`; C positive finite; tol ≥ 0;
  l1-ratio only with `'elasticnet`. **L4-l.** `define-predictor` with the
  accuracy scorer through label codes and the generics `predict-proba`,
  `predict-log-proba` and `decision-function`. **L4-m.** Binary is one
  sigmoid row. **L4-n.** Softmax intercepts as cuML returns them; tests
  centre. **L4-o.** A column exactly constant over the counted rows gets
  coefficient 0; one that varies with σ_j ≤ 16·u_T·max|x_j| is refused
  ("centre it"), since its signal may sit in its last bits (r1 H1).
  Measured (r1a): a column's own rounding noise, fl(fl(a + c) − a), gives
  σ/(u·max|x|) ≤ 2.7; one row k ulps off gives 0.08·k. From 2⁵u to 2²⁴u
  (f64) the solver stops short and the check refuses; the 2⁻²⁰ (f64) and
  2⁻¹⁰ (f32) relative spreads fit at tight tol. K centres the column
  gradient with an intercept (g_j − x̄_j·∂F/∂b): an offset column z + 2⁸
  was accepted with coef −0.0042 against −0.367 uncentred, and is refused
  centred. Without an intercept K divides by the centred spread too (the
  RMS for a column constant to X's dtype, which stands in for the
  intercept): columns on a common offset of 10⁴ were accepted at
  coef ≈ 2·10⁻⁶ (chance accuracy) and are refused at the cutoff. f64
  offsets from 300 to 10⁴ then need tol 10⁻⁶; in f32, 300 without a
  penalty and 10³ up are refused at any tol (measured r3, n 400). σ_j is computed as a·√(Σw((x − x̄)/a)²/W), a = 2^⌊log₂ max|x_j|⌋,
  bitwise the old value in range; a kept column whose σ is not finite is
  refused naming its magnitude. The staged penalty is range-checked in X's
  dtype (#24 names that dtype). Above the largest staged l2 the solver
  resolves, counted per row (l2/m) under `penalty-normalized` and raw
  without it, the penalty is refused as too strong to resolve at X's
  scale: 2²¹ (f32, and f64 with an intercept), 2⁴⁶ (f64 without).
  Measured (r3, N(0,1)·2⁻ᵉ data, m 200, 2000 and 20000, C 0.01, 1 and
  100, the bound lifted): every fit stops at the cutoff
  from l2/m 2^21.7 (f32 with an intercept), 2²³ (f32 without), 2^26.4
  (f64 with) and 2^49.7 (f64 without). Below that, failures are sporadic
  and keep the cutoff's message: f32 from 2^15.7, f64 with an intercept
  from 2^21.7, f64 without from 2⁴⁷. The f64 bound sits at its first
  failure, so it refuses some fits that converged, up to 2^26.4. No fit
  outside the default tol's cap was accepted. `'balanced` with uniform
  sample weights takes its class weights from the counts, n/(k·n_c).
  **L4-q.** Separation is not refused.
- **L4-p.** Raw breast-cancer is refused (R2): Python cuML's point there is
  off the float64 oracle by more than S4's cap (measured 0.98 f64, 0.99
  f32, against 3e-2 and 8e-2).
- **Close-out B1 (#127, #126, #125, 2026-11-18).**
  - #127: `label_classes` returns a device y's sorted classes, so a
    class-weight hash on device labels moves O(k) to the host, not y.
    The host-bytes test counts the Racket heap only
    (`current-memory-use 'cumulative`): a host copy of y made inside the
    shim, in malloc'd or pinned memory, would not show in it.
  - #126: a cutoff whose kept spreads differ by more than 2^8 advises
    "standardise the columns". With fit-intercept or under `'none`, a
    fit the check refuses is solved again (`logistic_solve.cpp`,
    `rescued`), from zero and then from the first solve's point mapped
    into the new coordinates: kept columns centred with fit-intercept
    (means folded into the intercept), each staged by its own power of two
    under `'none` (the loss depends only on Xw), the shared exponent
    otherwise; without fit-intercept only the per-column staging, only
    under `'none`. The answer is mapped back to the first solve's
    coordinates and passes the same check there, or the fit is refused.
    The rescue's solves share the one max-iter budget, so n-iter
    counts every solve and is at most max-iter (Python's `n_iter_`). A
    first solve that reaches max-iter and fails the check is not
    rescued; its refusal says "raise max-iter". A failed rescue's
    refusal names its last finite attempt's residual and bound (the first
    solve's when none was finite), and the iterations of every solve, so
    a rescue that spends the budget also says "raise max-iter". Fits the first solve accepts run the same code as before,
    bitwise.
    Epoch-second timestamps over a minute (offset 1.7e9) fit at the
    default max-iter (n-iter 14-25). Raw breast-cancer is refused at the
    default max-iter in both dtypes for every penalty (R2 again) but
    one: float32 l2 at C 0.01 is accepted in about 2 runs in 5 (18 of
    48, and 5 of 12 in the r1 re-review), within the check's bound; under
    `'none` it fits to K <= 1e-7 max(F, 1) given room: float64 with an
    intercept at 20000 (n-iter 11717), without one at 6000 (4084),
    float32 with one at 6000 (2322-3134).
  - Raw breast-cancer's accepted fits depend on max-iter, so their caps
    do too: S4's caps hold at the default max-iter, and above it each
    capped arm has its own cap, twice the worst gap to the float64
    optimum over its runs (24 f64, 48 f32), a regression pin, not an
    acceptance rule (r1b ruling). The check is the contract; the first
    solve is Python cuML's bit for bit, so its fits stand. Gaps (worst,
    cap; share refused): l1 at max-iter 4000, f64 7.07e-2, 1.5e-1, 0/24
    (the first solve, every run the same); f32 1.32e-1, 2.7e-1, 87/248;
    elastic net at 4000, f64 4.88e-2, 1e-1, 0/24; f32 1.47e-1, no cap,
    325/398; l2 at C 0.01, f64 at 4000 4.41e-4, 9e-4, 0/24; f32 at 4000
    1.77e-3, 3.6e-3 until the next item, 6/48; f32 at 1000 8.06e-4,
    1.7e-3 until then, 30/48. The
    float32 elastic-net tail grows with the runs: its worst was 1.17e-2
    over the first 24, 8.06e-2 over 48 and 1.47e-1 over 248 (the r1
    re-review's 200 more); the r2 re-review's 150 more were refused 128
    times, worst 8.06e-2. A cap on a tail that keeps growing rules out
    no regression, so that arm has none (r3 ruling): an accepted fit
    has a finite gap and the oracle's float32 residual (`residual-of`)
    within the check's own bound. The float64 arms have only been
    accepted, so each must be accepted within its cap and a refusal
    fails it; a float32 arm is refused (the cutoff's message) or
    accepted within its cap or that bound, and each has done both; any
    other error fails either kind. At max-iter 1000 every
    other penalised arm is refused in 24 of 24 runs.
  - The float32 l2 arms have no cap either (#194): their tail grows too.
    At 4000, 1000 fits a side in alternating processes gave, on 26.8 and
    26.12: refused 157 and 146; gap median 1.96e-4 and 1.65e-4, 99th
    percentile 2.51e-3 and 2.37e-3, worst 5.2e-3 and 1.43e-2; above 3.6e-3
    4 and 2 (Fisher p 0.45). At 1000, 120 a side: refused 72 and 70, above
    1.7e-3 0 and 1. So a run of the 4000 arm failed its cap about once in
    330, on either version, and 4.39e-3, the gap of the run that failed,
    came up on both. The gap is that loose because the check bounds the
    gradient, and the raw problem is ill-conditioned: to first order, its
    bound (7.4e-4 at the optimum) allows a gap of 0.24. By the oracle, the
    202 distinct answers accepted at 4000 and the 12 at 1000 were all
    within it, at most 0.99 of it.
    The other arms keep their caps: each f64 arm gave one answer in 32
    fits, and f32 l1 (240 fits, 104 refused) none worse than 1.32e-1.
  - The float32 standardised breast-cancer l1 fit does not repeat: 40
    runs at 099f0c1 and 40 at this branch put its gap to the float64 fit
    between 5.0e-3 and 1.42e-2; `float32-gap-checks` is per penalty. l1
    (2.9e-2) and elastic net (1.7e-3) are one fit, twice the worst of 40
    runs. l2 is the second-smallest gap of 5 fits (r1c ruling: one run,
    2.2e-5 to 6.2e-4, cannot pin a 10x regression; r3 ruling: a median
    of 5 fails about 2% of runs), at 1.6e-4. One fit is above 1.6e-4 in
    69 of 500 runs (r1c's 200 and the r2 re-review's 300); the
    second-smallest is above it only when 4 of 5 are, 0.16% of runs at
    that rate (0.37% at its 95% upper bound). Over the 488 sliding
    windows of 5, the worst second-smallest is 1.93e-4 (1 window above
    1.6e-4) and the smallest 2.75e-5, so a 10x regression (2.75e-4 or
    more) fails. Elastic net's gaps have two modes (about
    1.5e-4 and 8.05e-4, 47 of 100 draws at the upper), so neither one fit
    nor a median of 5 pins a 10x regression of the lower one: its bound
    pins a regression only relative to the upper mode. Accepted as is
    (r2 ruling); what selects the mode is #142.
    The logistic twin file and the float32 breast-cancer file are split so
    each runs in about 25 s at `--timeout 45`.
  - The capped arms' float64 optima (l1 and elastic net at C 1, l2 at
    C 0.01) are pinned in `private/raw-logistic-optima.rktd` (our qn solver,
    tol 1e-10; l1 24919 and elastic net 22726 iterations, 12 to 60 s each
    by host load), not refitted per run;
    sklearn's saga at tol 1e-10 is off stationarity there (K/F 3e-2 after
    5 minutes), so it cannot be the pin. A GPU-suite test checks each
    pinned optimum to K <= 1e-5 max(F, 1) (the oracle's MPFR is not in the
    nix sandbox).
  - #125: not shipped. On the p4 grid, up to 3 warm restarts cut the
    median coefficient error of the 541 restarted fits only 1.49×
    (1.65× over change and line-search stops), short of the 2× bar, at
    0.16× the fit's iterations; each restart stops on the change test
    again (issuecomment-6985014426).
- **Close-out B2 (#124, 2026-11-19).** Unequal weights with 3 or more
  classes are fitted. `weighted_softmax.cuh` adapts cuML 26.08's
  `glm_softmax.cuh` (lines 33-181): each row's loss term and dZ column
  are multiplied by its L4-b weight w̃ = w·m/W, so the loss is
  Σ w̃(lse − η_y)/N and the gradient (linearBwd's /N) is its derivative.
  `logistic_softmax.cu` runs it under qn's own `qn_fit`
  (L-BFGS/OWL-QN unchanged), read from the flake's `cumlSrc`; every other
  fit, unweighted multiclass included, still calls libcuml's `qnFit`.
  The check's K and the rescue's re-solves read the same w̃.
  - Reduction: a gtest pins equal weights to cuML's `Softmax` (the
    gradient bit for bit; the loss, which both kernels sum across blocks
    by atomicAdd, to (m − 1)·ε of that sum's order), and the loss and
    gradient to a float64 host reference under unequal weights, for
    m = 101 rows (several blocks, the last ragged) and
    k ∈ {2, 3, 7, 33} (33 > 32 takes the kernel's C > BX loops). The unweighted k=3 fit of
    `logistic-regression-twin-bits-test` is unchanged bit for bit; at
    f1f7ced and here its float32 and float64 fits print identically.
  - S1: integer class weights (k=3, unbalanced classes) and per-row
    integer sample weights fit as repeated rows within 1e-6.
  - Twin: sklearn's saga does not converge under sample weights (seed 44,
    l1, k=3: its K 0.083 against ours 5.6e-8), so the weighted twins
    give sklearn the equivalent repeated rows. Over seeds 40-51 our
    weighted fit's gap to it equals libcuml's unweighted fit of those
    repeated rows (Python cuML's path) to 1e-15 in float64. That gap
    exceeds T3's 1e-6 even unweighted for l1 and elastic net (float64
    maxima 2.5e-6 l1 k=5, 5.7e-6 elastic net k=5, 8.4e-6 elastic net
    k=3; float32 up to 4.4e-3 elastic net k=3, against 3.6e-3 for the
    repeated rows), so the bound is the repeated rows' gap plus T3.
  - Wine `'balanced`: raw wine is not stationary at sklearn's tight
    balanced fit (its K 6.7e-6, ours 8.6e-6; gap 4.2e-4 float64,
    2.2e-3 float32), so it is held to the default-tol cap; standardised
    wine is within T3.
  - Rescue: epoch-second timestamps with three classes and weights
    1 + (i mod 3) are refused by the first solve (K 0.25 above 6.8e-3)
    and fitted by the rescue; a rescue that re-solves unweighted fails
    the check.
- **Deviations accepted.** Missing classes weigh 1 (L4-r); house wording
  for the y length, negative weights, zero weight sum and #24; a
  column-reach cap in place of `shared_cap`; Racket refusals raise
  `exn:fail:cuml`; X with no columns is refused.
- **Bounds the implementation measured (disputes of the spec's).**
  E9: the decision is within (p+1)u·Σ|terms| (spec u·Σ, measured
  2.5u at p = 4). E12: binary Σp within u (measured 0.5u). E14:
  |exp(l) − p| ≤ 4u(1+|l|)·(max(p, 1−p) binary | p), since binary
  p₀ = 1 − p₁ is only absolutely accurate (spec 4u·p, measured 86849
  binary, 8.3 multiclass; with the new bound ≤ 1.52). T4 multiclass:
  (k+3)u(1+|log p|) relative (spec 4u, measured 18u in float32, from
  Python's float32 z − max that exp amplifies). T1: X must be
  row-major (house `rows_of`, as L1–L3), so the twins run row-major
  and col-major X is a refusal row; float32 multiclass fits under l1
  or elasticnet repeat on neither side at 150–200 rows, so those rows
  compare within a bound per class count (three classes 2.04e-4, five
  2.98e-3) and the rest stay bit for bit. Each bound is twice the worst
  of its rows in #133's repeat study: 50 fits a side of each such row
  under a `-j 4` load, every pair of ours and Python's (2,500 a row),
  worst 1.49e-3 (five classes, elasticnet, no intercept; 303 pairs above
  S3's old 1e-3), three classes at most 1.02e-4; 3 of our 400 fits
  logged a failed line search (five classes, l1: n-iter 58, 34 and 36
  against 63 and 38), Python's n-iter has 3 such outliers there, and
  none is in the worst pair. R1 and R3:
  sklearn's point is not a 1e-6 oracle on the real sets (lbfgs stops
  on ftol = 64ε, breast-cancer l2 K 1.1e-8 at sklearn's point and
  8.6e-7 off our tol-0 fit, iris 1.1e-6; saga takes 70 s for l1 and
  lands 1.8e-6 off), so a float64 fit is certified by its 128-bit
  residual, K ≤ 1e-7·max(F, 1) (measured ≤ 3.9e-8), l2 is held within
  1e-5 of sklearn's, a float32 fit within 1e-2 of the float64 one
  (measured 5.4e-3, l1), and accuracy to a row of sklearn's.
- **Oracle: glmnet (#131).** bkc39/glmnet's coordinate descent, a
  test-only flake input, at `#:standardize? #f`. glmnet is
  GPL-2.0-or-later, so its tests are a package of their own,
  `cuml-glmnet-test` (that licence, in no catalog), and cuml-test stays
  Apache-2.0 without it. glmnet takes no weights, so integer weights are
  replicated rows.
- **glmnet, the mapping.** Binomial and multinomial: λ = 1/(C·W), α the
  l1 share; a factor of 2 either way moves the coefficients 2e-3 to 1.2
  (relative). Gaussian: glmnet divides its whole penalty by sd(y)
  (`standard` in the vendored Fortran), so λ = alpha·r + s·alpha·(1 − r),
  α = alpha·r/λ, and ridge is λ = s·alpha/W against cuML's alpha.
  `glmnet-oracle-test`, which needs no GPU and runs in the `racket`
  check, pins both against the host optima: the gaussian fits within
  1e-10 of `oracle-elastic-net` and `oracle-ridge` (unweighted and
  ×64-weighted 20×2), l2 binomial, intercept included, within 1e-7 of `logistic-newton`
  (measured 8.9e-12 unweighted, 2.2e-8 weighted at C 10 with an
  intercept), and a weighted multinomial fit is its fit on the
  replicated rows. λ×2 fails the gaussian, ridge and binomial cases; the
  multinomial case compares glmnet with itself on the replicated rows, so
  only dropping the replication fails it. sd(y) uncentred fails both
  gaussian cases. The multinomial λ is pinned only by the GPU suite.
- **glmnet, the bound rule.** glmnet is run tight enough that the gap is
  cuML's own stop, not glmnet's: thresh 1e-26 gaussian (at 1e-14 it
  stops up to 1.35e-7 from the exact optimum on 20×7; at 1e-26 within
  1e-12 on every unweighted `law-cases` draw), 1e-20 logistic, 1e-18
  multinomial (iris l1 at C 1 with an intercept converges no tighter). Then each float64
  bound sits above the worst measured gap of its trial and below the gap
  a 2% error in λ makes in every setting of it; each float32 fit is held
  to the float64 fit of the same setting (as L4's twin), not to glmnet.
  Measured tight-tol gaps, float64 against glmnet:
  - gaussian, every unweighted `law-cases` draw and the weighted ones
    with their dyadic weights times 64 (the 5000-row weighted draw is
    skipped: about 400k replicated rows): 1.2e-10, ridge 1.4e-13, bound
    10·tol = 1e-9; diabetes 5.7e-9, bound 5e-8. float32 against glmnet,
    roundoff-bound: 1.1e-6 (bound 2e-6), diabetes 9.9e-6 (1e-4). At the
    default tol, 1.2e-3 (20×7), bound 10·tol = 1e-2.
  - logistic: blobs 1.2e-9 (bound 1e-8), weighted 1.7e-6 (1e-5),
    breast-cancer 3.2e-5 (1e-4), three blobs 2.8e-7 (1e-6), iris 1.2e-5
    (5e-5), wine 1.5e-6 (1e-5). Multinomial coefficients are compared
    uncentred (only the intercepts are centred), so a per-feature shift
    that leaves the probabilities alone is caught.
  - float32 against the float64 fit: blobs 2.2e-5 (bound 1e-4), weighted
    5.5e-3 (1e-2, l1 C 10), breast-cancer 6.6e-3 (1e-2), three blobs
    6.7e-4 (2e-3), wine 8.7e-4 (1e-2), iris at C 0.1 1.8e-3 (1e-2).
    Iris runs C 0.1 and 1 in float64 and C 0.1 only in float32: float32
    OWL-QN stops 1.8e-2 from the float64 fit at l1 C 1.
  - what the bounds catch: glmnet's λ×1.02 fails all 84 float64
    logistic settings; glmnet at thresh 1e-14 fails 106 of the 20-row
    gaussian settings at 1e-9; a per-feature shift of the multinomial
    coefficients fails every multinomial setting (the old centred compare
    passed all 43). A float32-only C×1.02 is caught in 15 of 18 unweighted
    blobs settings, 3 of 12 breast-cancer and none of the 18 weighted:
    there float32 OWL-QN's own stop (up to 5.5e-3) is as large as the
    error.
  At the default tol the blob and wine fits are within the default-tol
  cap; breast-cancer l1 (4.4e-2 at C 1, 8.1e-2 at C 10, f64) and iris l1
  (5.1e-2) are not, and iris at C 10 is refused at max-iter 1000.

## Decisions recorded in leg L5 (#91): minibatch SGD

Probed on the 3090 Ti (libcuml 26.8.0, Python cuML 26.08.00, sklearn
1.8.0); the probes p0–p11 are in the leg's scratch, the source is
`cpp/src/solver/sgd.cuh`. The reference is its own section file,
`reference/mbsgd.scrbl` (L5-m), since `linear-model.scrbl` is at the
500-line limit.

### Semantics

- **Objective.** With an intercept, upstream centres X and y and sets
  b = ȳ − x̄·w after; the intercept is never penalised. Over w:
  squared mean((y − Xw)²) + P(w); log mean(−y log σ(z) − (1 − y) log(1 − σ(z)))
  + P(w); hinge mean(max(0, 1 − yz)) + P(w), y ∈ {−1, +1}. P: `'none` 0,
  `'l2` α‖w‖², `'l1` α‖w‖₁, `'elasticnet` α(1 − r)‖w‖² + αr‖w‖₁ (r read only
  under `'elasticnet`). No sample weights.
- **sklearn mappings** (exact minimisers): `'l2` is Ridge(nα); `'l1` is
  Lasso(α/2); `'elasticnet` is ElasticNet(A, L) with A = αr/2 + α(1 − r),
  L = (αr/2)/A; `'none` is LinearRegression; `'log` with `'l2` is
  LogisticRegression(C = 1/(2αn)).
- **Schedule.** Minibatches of batch-size rows in the current order, the
  last one partial; t counts batches from 1 across epochs, stored in the
  float type. Each batch: w −= lr·(∇loss_batch + ∇P), ∇P: l2 2αw, l1
  α·sign(w), elastic net the sum. lr: `'constant` eta0; `'invscaling`
  eta0/⌊t⌋^power-t; `'adaptive` starts at eta0 and is divided by 5 when the
  stop counter fires while lr > 1e-6 (absolute floor; the counter resets).
- **Stop rule.** Only with tol > 0: after epoch e the full centred loss
  plus P is L_e (hinge: the sum over rows); for e > 0, L_e > L_(e−1) − tol
  counts, an improvement resets; n-iter-no-change + 1 consecutive
  non-improving epochs stop `'constant` and `'invscaling`. Against the
  previous epoch's loss, not the best (sklearn's). No n-iter (L5-f).
- **Gate (L5-d).** In the shim, in double, on the caller's uncentred X at
  (w, b): refused when any coefficient or the intercept is not finite, or
  F_end > F_start·(1 + s) + A + floor, F the objective above in its mean
  form (hinge too) and F_start its value at w = 0 with b = ȳ (squared with
  an intercept) or 0: var(y) or mean(y²), log 2, 1. s = .025 and
  A = c·k·eta0·(α·r)² with c = 3.5, k the fitted coefficients (d, plus 1
  under fit-intercept: the ones column, or for squared loss an upper
  bound) and r the l1 share (1 for l1, l1-ratio for elastic net, 0 for l2
  and none); eta0 bounds the step under every schedule. A covers an l1 or
  elastic-net fit whose optimum is w = 0: each coordinate oscillates by
  about eta0·α·r, the penalty rises by α·r·|w|₁ and the loss can fall by
  no more (|∂loss_i(0)| ≤ α·r there), so the rise is about 2·k·eta0·(α·r)².
  Measured on F10-C's zero-optimum l1 problems the rise is at most
  1.644·k·eta0·(α·r)² (overlap hinge α 1, bs 1, every eta0 to .05): bs-1
  gradient noise adds to the oscillation, so c = 3.5 leaves 2.13×. The
  classifier's A is capped at 4·F_start (fix r1e): uncapped, a large eta0
  makes A large enough to hide divergence (ratios to 3,721 at eta0 1,
  F10-C). The regressor's A is capped at 0.25·max(1, k/800)·F_start
  (#134, F10-R, F10-W), and where F_start is round-off (F_start ≤ m·floor,
  m 32 in float64 and 1 in float32, F10-R round-off) without fit-intercept
  at 0.25·mean(y²), the zero model's loss there; with fit-intercept an l1
  or elastic-net regressor at round-off is judged against the zero model
  b = ȳ, w = 0 instead, refused ("y is constant to round-off and ...;
  lower #:eta0 or #:alpha") unless every |w| ≤ 2·eta0·α·r, two penalty
  steps, and |b − ȳ| ≤ 1e-6·|ȳ| (r3; a cap of .25·mean(y²) uncentred
  there passed a fit off the constant by up to about ȳ/2), and any regressor with fit-intercept at
  round-off is refused when √loss > 2⁻¹⁰·|ȳ| + √floor (r4b, F10-R
  round-off). A and both caps scale with y², so the
  caps are y-scale-invariant, and they keep A finite for any finite
  F_start and mean(y²) (uncapped, A is inf in float64 above α ≈ 1e154 and
  passed any finite fit; uncapped at round-off with no other check, a
  constant y = 1.7 passed at prediction RMSE up to 9.8e146); a fit of a
  constant has the two bounds instead, which hold for no diverging fit.
  F10-R separates its good
  fits (largest need 0.0734·F_start) from its bad ones (smallest 0.606).
  The largest rise a good classifier fit needs at the default eta0 is
  breast cancer log l1 α 10, ratio 3.21, inside the capped limit of
  5.025·F_start; lowering eta0 shrinks A and the oscillation alike, so
  "lower #:eta0" still clears every refusal a cap adds. The
  floor is 1e-12·F_start + 10·ε_T²·mean(y²) for the regressor, ε_T the
  dtype's machine epsilon (round-off of y's magnitude: a constant y, or a
  float32 y far from 0, whose residuals are quantised at ε·|y|), and
  1e-12·F_start for the classifier. s is set by F10-C: .025 refuses every
  setting the review found at chance above the zero model except one that
  A admits at eta0 1, and refuses no good fit at the default eta0; it
  refuses 10 good fits at eta0 .01, which no constant s can avoid (F10-C).
  The gate catches blow-ups and fits ending above F_start·1.025 + A + floor, A at
  most 4·F_start for the classifier and as above for the regressor under
  l1 or elastic-net. Above round-off it also refuses a regressor whose
  loss without the penalty ends above F_start·1.025 + min(floor,
  .025·F_start), a fit worse than the zero model (with an intercept,
  in-sample R² below −.025 − min(floor/F_start, .025), at worst −.05),
  "the loss rose from … to …; lower #:eta0" (F10-W r2; r3 capped the
  floor's share, whose + floor admitted R² down to −(.025 + floor/F_start),
  about −1 at float32's round-off edge: storing b in the dtype raises the
  loss by at most floor/40 < .025·F_start, inside the slack, and the share
  is kept for the f32 near-constant elastic net, F10-R round-off). It
  passes a fit at or below those which predicts badly
  (F10-C: e.g. bc hinge l2 α 10, eta0 .05, bs 1, f32, accuracy .097;
  blobs hinge l2 α 10, eta0 .1, bs n, 200 epochs, accuracy .12). Both
  refusals advise lowering eta0, and print both values to 6 significant
  figures. A y whose F_start or floor is not finite (float64 |y| above
  about 1.3e154, or with fit-intercept |y − ȳ| above it; each term of a mean is
  divided by n before the sum) is
  refused before the solve, "y is too large to check the fit; rescale
  y" (fix r1f, r1g). So is a y the solver's own sums in X's dtype could
  overflow (#135): float32's sums overflow long before the double
  checks, and the fit was then refused as not finite with "lower
  #:eta0", which no eta0 clears. Bisected at eta0 1e-30 (2 epochs,
  n 2 to 20,000, X unit or ×1e3, batch 1, 32, n, with and without
  fit-intercept), the first non-finite iterate comes at Σ|y| ≥ 1.01·max
  under fit-intercept (the centring mean's sum) or at
  max_j Σ_i |x_ij|·|y_i − ȳ| ≥ 0.646·max (a batch's gradient sum), max
  the dtype's largest value. The refusal bounds both before the solve:
  m·Σ|y − ȳ| with m = max|x| (2·max|x| under fit-intercept, which centres
  X) or, under fit-intercept, Σ|y|, above max/4; ȳ is 0 without
  fit-intercept. Its bound is at least the measured sum, so it refuses at least 2.5×
  below every measured overflow;
  in float64 it needs m·Σ|y − ȳ| above 4.5e307. An X column whose Σ|x|
  exceeds max/4 is refused "rescale X" with or without fit-intercept
  (r1, r2): without it such a column has max|x| ≥ max/(4n), and a stable
  step, below 1/max|x|², rounds to 0 in the dtype for any n ≤ 2^31
  (float32 X ≈ 3e36, no intercept, was refused "lower #:eta0" at every
  eta0 down to 1e-37). Each of alpha, tol, eta0 and power-t is checked
  against X's dtype right after its own range, in settings order: one
  that overflows it, "alpha: 1e+150 overflows float32", or an alpha or
  eta0 that rounds to 0 in it, "eta0: 1e-50 rounds to 0 in float32"
  (fix r1g).
- **Seeds (L5-e).** `#f` is cuML's fixed order (`initShuffle` reseeds
  mt19937 with 0); an integer s permutes the copy's rows by Fisher–Yates
  over std::mt19937(s), i from n − 1 down to 1, j = g() mod (i + 1), only
  with shuffle. numpy's `RandomState(s)` raw output is the same stream, so
  the twin's `permute` op replays it (T4).

### Findings

- **F3 objective** (bs = n, shuffle off, tol 0, eta0 .05, 256×4, coef
  relative error to the f64 optimum): l2 α .1 at 10/100/1000 epochs
  3.6e-1/1.0e-4/7.4e-16 (f64), f32 3.5e-7 at 1000; l1 α .05 6.8e-16/3.45e-7
  (f64/f32); elastic net 6.1e-16/3.3e-7; none 1.3e-15/5.95e-7; log without
  intercept, eta0 .5, α 1e-2, 4.5e-9/7.1e-7. Minibatch 32, 1000 epochs:
  constant eta0 .01 5.25e-4, 1e-3 1.09e-5; invscaling .05/.5 4.5e-6. Those
  floors are one draw's: over this repo's `normal-rows` 256×4 seeds 1–8
  (f64) they range constant 1e-3 6.3e-6–4.96e-5, invscaling 3.1e-6–2.41e-5,
  constant .01 3.1e-4–1.15e-3. O6 runs on the spec's seed 5 (F3's) and holds
  each bound above that range: constant 1e-3 within 1e-4, invscaling
  5e-5, constant .01 3e-3.
- **F10 gate study** (1824 fits: normal 512×6, mixed column scales,
  diabetes as shipped and standardised × dtype × learning rate × eta0
  1e-4..10 × batch 1/32/n × l2/none × epochs 1/10/200): 118 non-finite (87
  f32). F_end > F_start refuses 352 finite fits, none within .1 relative
  coefficient error of the optimum (largest F_end/F_start among error < .1
  is .498, among error < .01 .021); 280 of 280 fits with error > 10 are
  refused. Re-run under F_end > F_start·(1 + 1e-3) + floor (fix r1a): the
  same 352 refused, none within .1 (smallest refused error .977), 280 of
  280 with error > 10 refused; no fit has a ratio in (1, 1.001], and the
  floor is below 1e-11·F_start on every set. Re-counted under the 1e-2
  slack (fix r1b): the same 352 refused, none within .1, 280 of 280 with
  error > 10 refused; the smallest refused ratio is 1.311, so no fit has a
  ratio in (1, 1.311) and the 0.1 slack (fix r1c) refuses the same 352.
  Near-zero optima (bs 1, α 10, l2, eta0 .05, the gate test's data) rise
  to ratios 3.02 (regressor), 1.028 (log) and 1.072 (hinge, accuracy .791
  against .941 at eta0 .01); the r1d gate (A = 0 under l2, s .025) refuses
  all three, and eta0/10 clears every one. These are F10's regressor
  numbers: the classifier gate is set by F10-C.
- **F10-C classifier gate study** (r1 review; 23,174 fits, log 11,576,
  hinge 11,598: l2, l1 and none at α 1e-4..10 on blobs 512×6 seed 43,
  overlap 512×6 sep .3 seed 45, imbalanced 512×6 10% minority, standardised
  breast cancer 569×30; eta0 1e-4..1, bs 1/32/n, constant/invscaling,
  epochs 1/10/200, f32 and f64; gap = F_end − best known F). Good fits
  (gap < .1) reach ratio 1.136 (log) and 1.098 (hinge). Eleven settings end
  above the zero model at or near chance (ratios 1.038–1.096, gap ≥ .2):
  the r1c slack .1 accepted all of them; s .025 with A refuses every one
  but imbalanced log l1 α .1 eta0 1 (ratio 1.038, A/F_start .35); the
  closest must-refuse row is blobs log l1 α .1 eta0 .1 (1.06206 against
  1.06035), and the gate test's three chance-fit rows clear their limits
  by .17%, .19% and .3%. No s separates these from the good fits: at eta0 .01, bs 1,
  overlap's good fits reach 1.104 (log l1 α .1) and 1.068 (log l2 α 1),
  so s .025 refuses 10 good fits at eta0 ≤ 1e-2 and none at the default
  1e-3. Uncapped, A admits the zero-optimum oscillation at any eta0: of
  1,940 fits with gap > 1, r1c refused all, s .025 with A accepts 1,402,
  every one l1 (log 690, hinge 712; α 1 or 10 but 4 hinge α .1 at eta0
  1), at ratios up to 4.5 at eta0 1e-3 and 3,721 at eta0 1. The cap at
  4·F_start refuses 1,016 of them, all at eta0 ≥ .01 (.01: 78, .05: 162,
  .1: 174, .3: 250, 1: 352); the 386 left end below 5.02·F_start, 28 at
  eta0 1e-3 (breast cancer α 10, ratio ≤ 4.51). It refuses no fit with
  gap ≤ 1 that the uncapped rule accepts, so the good fits refused stay
  the 10 at eta0 .01 and none at 1e-3; every must-refuse row stays
  refused. F10 (p7, 960 fits) is l2 only, so A = 0 and the cap is moot.
- **F10-R regressor gate study** (#134; 25,920 fits, uncapped regressor:
  l1 and elastic net at l1-ratio .15 and .5, α 1e-4..10, eta0 1e-4..1, bs
  1/32/n, constant/invscaling, epochs 1/10/200 (not bs 1 × 200 above 32
  rows), f32 and f64, on normal 512×6 seed 3 (noise .5), diabetes 442×10
  standardised X and raw y (var 5,929), small-y (512×6 seed 5, y × 1e-3)
  and small-n (3×3, 8 seeds)). F_opt is the lesser of a host
  coordinate-descent optimum in double and every finite fit's objective;
  g = (F_end − F_opt)/F_start, and need = (F_end − 1.025·F_start −
  floor)/F_start is the cap a fit needs to pass. Fixed before reading any
  gate value: good is g < .1; bad is g ≥ 1 (the excess over the optimum is
  at least the zero model's objective) or in-sample R² < 0 on a problem
  whose optimum has R² ≥ .1. Uncapped, the gate accepted 22,438 (3,222
  rose, 260 not finite): 8,090 good, 1,710 bad (the 30 bad by R² are among
  them), every bad one only through A (need .606 to 1.7e7: small-y and
  small-n at large α·eta0, e.g. small-y l1 α 10 eta0 1 bs n invscaling 10
  epochs, g 1.69e7); diabetes has no bad fit and no good fit that needs A.
  The largest good need is .0734 (normal, l1-ratio .5, α 10, eta0 .01, bs
  n, 1 epoch), the smallest bad .606 (small-y, l1-ratio .5, α 1e-3, eta0 1,
  bs n, 1 epoch, g 1.34): every cap in [.1, .5] refuses no good fit and all
  1,710 bad; cap 1 keeps 16 bad, the classifier's 4 keeps 410. The cap .25
  (3.4× the largest good, 2.4× below the smallest bad) refuses 2,148 fits
  accepted uncapped (0 good, 1,710 bad, 438 neither); eta0/10 clears 784,
  /100 458 more, /1000 170, lower 34, and 702 are at the grid's eta0 floor
  1e-4 (cap since r1: .25·max(1, k/800), F10-W). Caveat: the good side is tautological. A fit the cap refuses ends
  above 1.275·F_start (the slack and the cap), and F_opt ≤ F_start because
  the zero model is a candidate, so every cap refusal has g > .275 and no
  good fit (g < .1) can be one. The bad side is measured, not derived: a
  learnable problem could rise less than .25·F_start and still fit badly,
  and a fit whose g is large only because the l1 oscillation's penalty is
  large next to F_start can predict as well as the optimum (F10-W).
  The cap bounds what A can hide; it does not certify the fit. The cap
  refuses no test row with g < .1. Its new refusals among them, each refused
  at the defaults in f32 and f64 alike and passing at a lower eta0, are now
  refusal rows: `mbsgd-gate-small-n-test`'s l1 α 10 regressor (3 columns,
  eta0 1e-3) on 13 of 20 seeds at 2 rows (g .313 to 3,327, seed 1187 at
  F_start 7.2e-5) and 11 of 20 at 3 rows (g .322 to 15.9), and its 4-row
  and 6-row seeds (g .612, .607); and `mbsgd-gate-documented-test`'s
  300×5, y × .01, l1 α 1 (g 8.12, passes at eta0 2e-5). The accepted rows
  reach g .266 (2 rows, seed 1261). The lowest eta0 a refused row needs is
  1e-6 (seeds 1002, 1187), the highest 5e-4.
  The refused small-n rows' g is the same in f32 and f64 to 3 figures
  (.314 to 3,330). By predictions, 36 of its 52
  refused fits have in-sample R² within .02 of the optimum's: their g is
  large because α·|w|₁ of the oscillation is large next to a tiny
  F_start, not because they predict badly. They stay refused (r1 ruling).
- **F10-R round-off** (r1, r2). A constant y under l1 or elastic net has
  F_start of 0 to an ulp² of y (the mean's rounding: 0.3 f64 3.1e-33,
  1e6 f64 1.4e-20), so a quarter of it refused the oscillation at the
  defaults (rise 3.8e-11 under l1 α 1e-4). Round-off is F_start ≤ m·floor:
  a constant within ±1 ulp has F_start ≤ ((1 + e)·ε·y)², e the mean's
  error in ε·|y|; f32's mean is summed in double, so e ≤ n·2⁻⁵³/ε ≤ 2 even
  in sequence and 3² < 10 gives m = 1; f64's is at most log2(n)/2 ≤ 16 for
  a tree sum and 17² < 32·10 gives m = 32 (a 3e6-row f64 constant passes,
  reviewer probe). r1's single m = 32 called up to about 18·ε·|ȳ| of real
  f32 spread round-off: y = 1e6 + 1.5·x₁ + .5·e (300×4, var 2.35) passed
  l1 α 100 eta0 .1 at R² −70.8 and α 1e4 at R² −7.2e5 (r2). At round-off A
  is capped at .25·mean(y²), the zero model's loss without an intercept:
  r1 left it uncapped, and y = 1.7 passed l1 α 100 eta0 .1 at prediction
  RMSE 10.9, α 1e150 at 9.8e146, and bs 1 invscaling eta0 1 at .17 (r2).
  r3: with fit-intercept that cap passed y = 1.7 l1 α .51 eta0 .3 off the
  constant by .0018 (and up to about ȳ/2 at larger α·eta0), so such a fit
  is now judged by the two bounds below, which refuse it in both dtypes;
  every row above is refused by them too. They hold for l1-ratio .001 to
  .15 at the defaults (max |w| .95 steps throughout). On X whose column
  means are exactly 0, b = ȳ whatever w, so only the coefficient bound
  acts: it passes l1 α .51 eta0 .6 one batch at max |w| .42 (2·eta0·α·r =
  .61) and refuses eta0 .72 at .75.
  Every constant 0.3, 1.7, 1e6 under l1 and elastic net passes at the
  defaults in both dtypes with |b − y| ≤ 1e-6·|y| (worst 1.4e-7, the f32
  rounding of 0.3) and every |w| ≤ 2·eta0·α·r (worst .95·eta0·α·r), over X
  seeds 3, 5, 7, 13. Near-constant y = 1.7 + 1e-6·e (300×4, defaults α
  1e-4): F_start 1.08e-12, 2.6 f32 floors, so f32 is now above round-off.
  Under l1 it is refused (g 33.2, R² −.078 against the optimum's 0: it
  predicts worse than the zero model); under elastic net it passes the
  cap and the loss guard (loss 1.0251·F_start, R² −.025, inside the
  slack plus the floor's share). Above round-off (m = 1) the cap refuses
  the default f32 l1 fit of y = 1.7 + s·e or 1.7 + s·x₁ from 2.3 floors
  to 41.9 (noise, s 1e-6 to 4e-6) and to 149.3 (signal, s 1e-6 to 8e-6),
  all "objective rose"; the noise fit passes at s 8e-6 (167.9 floors, R²
  −.0017), and elastic net and l2 pass throughout (r2 reviewer probe
  near-constant-f32; s 1e-6 and 2e-6 pinned in
  mbsgd-gate-round-off-test; #141). No round-off multiple bounds these
  refusals: they stop where the oscillation's rise, 2.1e-11 to 3.6e-11 here,
  falls inside .25·F_start.
  r4b (H-A, H-B): at round-off with fit-intercept every regressor, under
  any penalty, is also refused when its prediction error √loss exceeds
  2⁻¹⁰·|ȳ| + √floor ("the fit's predictions are off by …"). r4's
  loss ≤ F_start·1.025 + floor refused 7 of the 19 round-off-test rows: an
  exact constant has F_start ≈ 0 while l1 leaves |w| ≈ eta0·α·r, a loss
  of 3e-14 at 6.2e-7·|ȳ| (f32 y = 0.3). At round-off the measure is the
  error relative to the constant. The share lies between that 6.2e-7, the
  largest at the defaults for |ȳ| ≥ .3, and 0.040 (y = 1.7 l1 α .51 eta0
  .1, r2; the intercept bound refuses it first), 2.6 octaves above their
  geometric middle; the smallest pinned row only this bound refuses is
  zero-mean elastic net α 1 eta0 .1, at 9.9e-3·|ȳ|. On zero-mean and
  standardised X, where b = ȳ whatever w and only the coefficient bound
  acted, it refuses 60 constant-std fits 0ba2ed9 passed (y = 1.7, l1 and
  elastic net, both dtypes, 1.03e-3·|ȳ| up to 6.5e4·|ȳ|; e.g. l1 α 10 and
  100 at eta0 .1, .57 to 6.5) and passes the 76 at most 9.66e-4·|ȳ|. In
  the other probes r4b ran no row moves: the 19 round-off-test rows,
  F10-W's 16, constant-q (worst accepted 7.2e-4·|ȳ|, y ≡ 0 32/32), constant-mid
  (its one accepted fit off the constant, f64 y = 1e6 l1 α 3e4 eta0 .1
  invscaling, is at 3.75e-5·|ȳ| and still passes), repro-h1, h1-wide
  and ordinary (768/768). Small constants do move (r4b reviewer probes
  small-c2; small-c's round constants fit exactly): a constant's l1 fit
  oscillates by an absolute amount, about eta0·α·r·√d (1.9e-7 at the
  defaults on standardised X, d = 4), so below |ȳ| ≈ 2¹⁰·eta0·α·r·√d,
  about 2e-4 there, a constant the fit does not reproduce exactly is
  refused by this bound: 3 f32 and 9 f64 of 45 l1 constants from 1e-5 to
  .033 that 0ba2ed9 passed (f64 y ≡ 1.1e-4 pinned refused in
  mbsgd-gate-round-off-predictions-test; y ≡ 1e-4 fits exactly and
  passes). On raw X the intercept bound already refuses them at 0ba2ed9.
  An absolute term in the bound would accept H-A's rows again, so the
  refusal stands (r4c ruling). H-B is accepted by ruling: R² at round-off
  measures rounding, not the fit. h1-wide's accepted fits with R² < −.05
  are all at round-off, within 6.0e-7·|ȳ| in f32 (27, F_start ≤ .96
  floors) and 6.5e-15·|ȳ| in f64 (25, ≤ 31.7 floors); y = 1e6 + .36·x₁ +
  .072·e (f32, R² −2.08, .89 floors, 6.2e-7·|ȳ| = 5.2·ε·|ȳ|) and an f64
  fit at R² −1.84 (14.1 floors, 4.4e-15·|ȳ| = 20·ε·|ȳ|) are pinned
  accepted, each checked for R² < −1, F_start at round-off and an error
  within the share (mbsgd-gate-round-off-predictions-test).
  Near the floor the loss guard (r3) refuses y = 1e6 + .5·x₁ + .1·e
  (f32, 1.73 floors) l1 α 1 eta0 .05 (R² −.14) and α 2 eta0 .02 (R²
  −.097), which the old + floor passed; it passes s .45 α 1 eta0 .02 (R²
  −.032, 1.39 floors) and s .42 α 1 eta0 .05 (R² −.027, 1.22 floors),
  inside −.05. f64 is refused under l1 (g 33.4, R² −.054) and elastic net (g
  .42, R² −.003, inside .02 of the optimum's 0; #141). No round-off
  multiple reaches f64 (it would need ~7e17). At 1e-5·e and 1e-4·e
  both dtypes pass.
- **F10-W wide lasso** (r1; n 200, d 500 to 8,000, y = x₁ + x₂ + x₃ +
  .5·e, l1 and elastic net .15 at α .1 and 1, eta0 1e-3, 1e-4, 1e-5, f32
  and f64, 3 seeds, 360 fits; and at eta0 3e-3 to .1, 1 seed, 96 fits).
  At the defaults the .25 cap refused 16 fits, all l1 α 1 at d ≥ 2,000
  (g .50 to 2.35), every one with R² within .02 of the optimum's or
  better: the oscillation's penalty, ∝ k·eta0·α², outgrows F_start. A
  tenth of eta0 passes them but predicts worse within the default epochs
  (d 2,000 R² .43 against .64). The cap is now .25·max(1, k/800), k the
  coefficients: it leaves every fit with k ≤ 800 as it was (every F10-R
  and test row has k ≤ 11), and the largest k₀ in .25·k/k₀ that passes
  every matching default fit is 875 (d 2,000 seed 21, need .572).
  Separation over both sets, by d (accepted max g / refused min g):
  2,000 .74 / 1.53, 4,000 1.10 / 3.28, 8,000 2.35 / 7.45; the refused
  are at eta0 ≥ 3e-3, and every fit with R² < 0 (smallest g 9.46, d
  8,000 eta0 3e-3) stays refused. No fit the new cap accepts and the
  old refused predicts worse than R² − .02. r2: validated at n 200 only,
  the widening passed n 12 × d 8,000 l1 α .6 at R² −.39 and n 10 × d
  8,000 α .3 (f32) at R² −1.18; the loss guard now refuses those. Rerun
  at n 10, 12 and 50 (same y, d and penalties, α .1, .3, .6, 1, eta0
  1e-3 and 1e-4, both dtypes, 3 seeds; n 12 × d 8,000 1 seed; 1,368
  fits): the widening admits 5 fits with R² < 0, all at d 8,000, n 10
  and 12 (R² −.41 to −1.18), and the guard refuses each; the other 36
  fits it admits over n 12 to 200 all have R² within .02 of the
  optimum's. The guard refuses no other fit, and no plain .25 cap with
  the guard passes the 16 (the guard only refuses), so the widening
  stays, with the guard.
- **F11 real data**, gap (F − F*)/F* against exact ridge α 1e-4: diabetes
  as shipped (column spread .048), cuML defaults .71 (coef .89 off); eta0
  .01 .107; sklearn SGDRegressor defaults .14. Diabetes standardised:
  defaults 4.8e-3; eta0 .01 1.63e-4; invscaling .01/.25 4.3e-3; adaptive
  .01 1.63e-4; f32 = f64 to printed precision. D1–D2 pin these.
- **L5-q (probed in part 1).** `sgdFit` indexes n × p in int: a float32 X
  of (2^30 + 1) × 2 fits coef[1] = 2.35e-41 (expected ~1e-3), correct at
  2^29 + 1. X of more than 2^31 − 1 elements, counting the ones column, is
  refused before S5 ("X: expected at most 2147483647 elements, got ~a");
  its range row is a gtest only (a Racket row needs 8.6 GB). Upstream row
  in `plans/upstream-bugs.md`. Only 2^30 + 2 elements (right) and
  2^31 + 2 (wrong) are probed; where between them the int indexing first
  goes wrong is unprobed, and the 2^31 − 1 cap is read from the int
  arithmetic. The element cap subsumes any column cap (n ≥ 2), so there is
  none.
- **E3 large cases** keep the spec's sizes and batches (2e5×20 at 256,
  1e6×20 at 4096) but are lighter: 4096 distinct rows cycled to the row
  count, and 5 epochs (raft has no bulk flvector->matrix; the law is about
  repeatability, not the data).

### Decisions

L5-a to L5-r as the spec recommended (the owner's table in the leg's
decisions comment): the classifier corrected in the shim; no staging; a
penalised ones-column intercept for `'log` and `'hinge` (deviation from
sklearn); the post-solve gate; `#:random-state`; no n-iter; α positive
finite; no predict-proba; power-t nonnegative finite; gemmPredict plus a
threshold-labels job; one class refused; two result structs; cuML's loss
names; l1-ratio range-checked always; L4's label code moved to
`private/labels.rkt`; hinge's tol passed through unchanged (U4).

## Decisions recorded in leg V0 (#168): binary support vector classification

### The probes the decisions rest on

**Q1. Ownership (Q-S4): the plan holds.** Probe p1: 4 kernels × 2 dtypes × (200×4, 3000×12), labels {3, 7}.
- **Bit-identical predict.** Predicting from a rebuilt struct matches predicting from cuML's own struct, bit for bit, in 16/16 cases. The rebuilt struct uses fresh copies of `dual_coefs` and `support_matrix.data`, the same `n_support`, `n_cols` and `b`, and the original struct is already freed by `svmFreeBuffers`. This holds for decision values (`predict_class=false`) and labels (`true`).
- **Optional fields.** It also holds with `support_idx = nullptr`, `unique_labels = nullptr` and `n_classes = 0` for the decision values.
- **What `svcPredictX` reads:** `n_support`, `n_cols` (asserts equality unless the kernel is precomputed), `b`, `dual_coefs` and `support_matrix` (`data`, `nnz`, and `indptr`/`indices` when sparse).
  - `support_idx` is read only for PRECOMPUTED.
  - `unique_labels` is read only when `predict_class`.
  - `n_classes` is never read.
  - The `buffer_size` argument (cache MiB) only batches the prediction.
- **Null struct.** `svmFreeBuffers` on a zero-initialised struct (`nnz = -1`, every pointer null) is a no-op.
- **Allocator.** `svcFit` allocates through `rmm::mr::get_current_device_resource_ref()` on the handle's stream, and `svmFreeBuffers` frees the same way.

**Q2. The label contract.**
- `svcFit` takes any two distinct values in X's dtype.
  - `getUniquelabels` gives the sorted `unique_labels`, with `n_classes = 2`.
  - `getOvrlabels` maps `labels == unique_labels[1]` to +1 and everything else to −1.
- Python 26.08 never calls `svcFit`. It encodes y to ±1 itself (class index 0 → −1) and calls **`svrFit` with `svmType = C_SVC`**.
  - Probe p1: `svcFit` with {3, 7} equals `svrFit`/C_SVC with ±1 equals Python `SVC.fit`, bitwise, in 16/16 cases: dual, support, b, n_iter and decision values.
- Predict:
  - `predict_class` gives `val + b < 0 ? labels[0] : labels[1]`.
  - Python gives `decision >= 0` → `classes_[1]`.
  - They agree on finite values; NaN gives labels[1] in C++ and classes_[0] in Python.
- One class or more than two: `svcFit` allocates `unique_labels`, then throws "Only binary classification is implemented at the moment". The allocation is owned by the model.
- Python's own refusals:
  - one class: "needs samples of at least 2 classes";
  - fewer than 2 rows: refused;
  - float labels such as 1.5: "Unknown label type: continuous".

**Q3. Parameter mapping (Python 26.08 `SVMBase._fit`, `SVC.__init__`).**
- **Defaults:** C 1.0, kernel `rbf`, degree 3, gamma `scale`, coef0 0.0, tol 1e-3, cache_size 1024.0 (sklearn: 200), max_iter −1, nochange_steps 1000.
  - `epsilon` is passed but SVC ignores it.
  - `random_state` is used only by `probability`, which is refused.
- **Gamma:**
  - `'scale'` is `1/(n_cols·x_var)`, with `x_var = X.var().item()`, the variance over **all n·d elements**. It is computed in Python with CuPy in X's dtype, then the division is done in double.
  - `'auto'` is `1/n_cols`.
  - A constant X gives a Python ZeroDivisionError.
- **Iterations:** `max_outer_iter = -1` becomes `max(100000, 100·n)`; `max_iter` is the total of inner SMO pair updates, with −1 meaning no limit.
- **Kernel names:** `'sigmoid'` → `TANH`.
- **Stopping:** `nochange_steps` stops after that many consecutive outer iterations in which |diff − diff_prev| < 0.001·tol.
- **Sample weights:** C_i = C·w_i in X's dtype (`InitPenalty`). A row with C_i ≤ 0 is in neither I_up nor I_low, so it never moves.
- **Out-of-range values Python accepts:** C ≤ 0, gamma < 0, degree < 0, a degree of 2.5, negative weights, and a class whose rows all have zero weight.
- **Where sklearn's `SVC` differs:** `cache_size` 200, and `n_support_` per class (cuML's is the int total). sklearn also has `shrinking`, `probability` and `break_ties`, and validates C > 0, gamma ≥ 0, degree ≥ 0, cache_size > 0 and tol > 0.

**Q4. Objective and stopping.**
- The solver minimises W(α) = ½αᵀQα − 1ᵀα with 0 ≤ α_i ≤ C_i and yᵀα = 0.
- With f_i = Σ_j dual_j K_ij − y_i (dual = yα), it stops when diff = max_{I_low} f − min_{I_up} f < tol. This is libsvm's maximal violating pair, taken over the working set: all rows when n ≤ 1024, otherwise the 1024 most violating.
  - I_up = {y>0, α<C} ∪ {y<0, α>0}; I_low = {y<0, α<C} ∪ {y>0, α>0}.
- Support vectors are the rows with dual ≠ 0, so α = 0 is excluded and α = C bounded vectors are kept, in ascending index order.
- b = −mean(f over free SVs), or −(b_up + b_low)/2 when every SV is bound.
- **Measured (p2, 288 fits):** 4 kernels, sizes {100×3, 500×8, 2000×16, 6000×10}, 3 seeds, C ∈ {0.1, 1, 10}, default tol, gamma `scale`, 5% label noise. Gap and margin violation are recomputed in float64 on the host from the returned attributes.

| dtype | max gap/tol | max margin violation/tol | max α/C_i − 1 | max \|Σdual\|/Σ\|dual\| | α=0 SVs |
|---|---|---|---|---|---|
| float64 | 0.9994 | 0.704 | 0 | 9.9e-17 | 0 |
| float32 | 1.618 (linear, 6000×10, C 10, 1808 bound, 235k iters) | 0.916 | 8.94e-8 | 3.6e-8 | 0 |

- Every returned dual has the sign of its row's y.

**Q5. Determinism.**
- **Bitwise repeatable.** 3 in-process repeats of 20000×20, f32/f64 × linear/rbf, gave 1 distinct result each (p4).
- **Python parity.** Python cuML equals raw `svcFit` bitwise (Q2).
- **Cache size (p3).** `cache_size` 0, 1e-6 and 1e9 gave identical `b`, `n_iter` and support count on p3's fixture; the branch's wider grid shows it changes the path (U8, "Measured on the branch").
- **Where results are not bitwise:**
  - **Class swap** is not bitwise (p6). |d + d_swap| is 0.0038 (linear), 0.0147 (poly) and 0.0011 (rbf), and 20.5 (sigmoid, a different stationary point).
  - **Zero weights against deleted rows:** the support (mapped back) is equal in 8/8 cases and the duals are bitwise in 5/8. The decision values differ by at most 1.86e-3 (f32 linear) and 6.4e-4 (f64 poly).
  - **Integer weights against repeated rows** are not bitwise: |Δdecision| ≤ 2.3e-3, Δb ≤ 8e-5, signs agree 100% (400×5, counts 1–3).
- **sklearn (p5, breast cancer standardised).** Our resolved gamma, tol 1e-3 on both sides, max |Δdecision| on the training rows:
  - linear 0.0196 (f32), 0.0185 (f64);
  - poly 0.0254, 0.0321, with 1 label mismatch where |decision| < 1e-2;
  - rbf 9.7e-4, 8.4e-4.
  - At sklearn tol 1e-10: linear 0.0094, poly 0.0274, rbf 6.5e-4.
  - `n_support` was equal for linear, poly and rbf.
  - **sigmoid:** 37 label mismatches, Δdecision 14.3, b −0.056 against 0.598. The kernel is not PSD, so the two solvers reach different stationary points.
  - **Separable blobs (400×4):** labels exact, Δdecision ≤ 7.2e-4.

**Q6/Q7. Edge cases.** p3: raw `svcFit` in a subprocess, 300×4, each dtype; p7: Python. A C++ throw through ctypes aborts (status 134). Behind `translate_exceptions` it becomes a catchable throw.

| case | upstream behaviour |
|---|---|
| C 0, −1, NaN | silent, n_s 0, b = 0.06 (mean y), it 0 |
| C +inf | runs, 59k iterations |
| cache 0, 1e-6, 1e9 | fine, same result |
| cache −1 | throws "Cache size should not be negative" |
| degree 0 | K ≡ 1, b 1.0 |
| degree −1 | runs |
| degree 40, coef0 1, γ 1 | throws "Working set has already been initialized!" (non-finite kernel) |
| gamma 0 | K ≡ 1 |
| gamma −1 | f32: b 2.06e15, non-finite decisions |
| gamma 1e30 | throws "Working set has already been initialized!" |
| max_iter 0 | n_s 0, b = mean y |
| nochange 0 | fine |
| tol 0 or −1 | spins 14 s (f32) / 37 s (f64), then throws "Working set has already been initialized!" |
| 1 row or 1 class | throws "Only binary…" |
| 3 classes | throws "Only binary…" |
| 2 rows | n_s 2, b −0 |
| 1 feature | fine |
| identical rows | fine |
| NaN or inf in X | **silent**: n_s 2, b −0, non-finite decisions |
| X·1e18 (f32, ‖x‖² ≈ 2^125) | silent garbage (n_s 282, b 1.0) |
| all weights 0 | silent n_s 0, b 0.06 |
| a negative weight | silent: runs, n_s 124, b −0.0214 (both dtypes) |
| a class at zero weight | silent n_s 0, b 0.06 |
| 50 zero weights | fine |
| raw precomputed | works (n_s 113, it 1087 f32 / 1020 f64) |
| Python precomputed | works (n_iter 1020) |
| Python dim mismatch at predict | ValueError |

- No case hangs. The longest was tol 0 in f64 (37 s before the throw). The outer loop is bounded by max(1e5, 100n).
- `max_iter = 0`, or tol ≥ 2, returns n_s = 0: at α = 0 the gap is exactly 2.

### The decisions

| id | question | recommendation | alternative |
|---|---|---|---|
| V0-a | Where do label kinds and codes live, now a second family needs them? | Move `labels.rkt` to `cuml-core-lib/cuml/core/private/labels.rkt` with the jobs passed in as a `label-jobs` struct. Each family exports `cuml_<family>_label_classes`/`_label_encode` through `CUMLRKT_LABEL_ENTRIES` over `common/src/labels.cu`. linear-model's behaviour is unchanged. | svm accepts host-list y only in V0. That breaks AGENTS's classifier rule and V3 inherits the gap. |
| V0-b | Fit through `svcFit` or Python's `svrFit`/C_SVC? | `svcFit` with 0/1 codes. It is bitwise equal to Python (16/16) and its labels contract is explicit. | `svrFit` with ±1, as Python does. Same bits, but it reads as SVR. |
| V0-c | A fit with no support vectors (tol ≥ 2, max-iter 0) | Refuse: "the fit has no support vectors; lower #:tol or raise #:max-iter". No zero-extent regions; `n-features` comes from `support-vectors`. | Python's intercept-only model, which needs a zero-row deposit and an `n-features` field. |
| V0-d | `n-support`: Python cuML's int total, or sklearn's per class? | Per class, `(list n₀ n₁)`. V3 needs it and sklearn has it; the entry names the departure. | Python cuML's int. |
| V0-e | `intercept` as a device-vector (1), or a flonum like the linear models? | Device-vector of 1 in X's dtype: Python's shape, and V3 extends it to k(k−1)/2. | A flonum, as `linear-regression-result`. |
| V0-f | Result layout with V1 in mind | Flat `svc-result` fields. V1's `svr-result` repeats the kernel fields; `kernel.rkt` and `svm_apply.cpp` are shared. | A nested `svm-kernel` struct field, which is less like Python's attributes. |
| V0-g | `#:max-iter` unlimited spelling | `#f` (Python's −1), else a positive int32. | −1 as Python, or a positive default. |
| V0-h | The `'precomputed` refusal's advice | Name the supported kernels. The message says "is not supported", with no issue number (the manual names no future work). | Name #170 in the message, as the brief suggests. |
| V0-i | Validation beyond memory safety: C > 0, tol > 0, cache-size > 0, degree ≥ 0 and integral, gamma ≥ 0, finite coef0, no negative weights | Refuse all of them, as sklearn does (Python cuML accepts them and gives garbage, U3/U4/U7). tol ≤ 0 and cache < 0 also throw or spin upstream. | Refuse only what throws (tol ≤ 0, cache < 0, overflow) and keep Python's permissiveness. |
| V0-j | gamma 0 | Allow it (sklearn and Python do; K ≡ 1 is degenerate but safe). | Refuse ≤ 0. |
| V0-k | Kernel overflow bound for rbf and sigmoid | γ·max‖x‖² ≤ 1/(16u_T): f32 2²⁰, f64 2⁴⁹. It refuses γ 1e30 and passes standardised data at any sane γ. | Probe a looser bound from cuVS's RBF expansion. |
| V0-l | X's dtype at predict when it differs from the fit's | Refuse, naming the fit's dtype. | Convert, as Python does. |
| V0-m | The sigmoid kernel's oracles | K, R, T and D only. No sklearn twin and no class-swap or weight agreement: it is not PSD, and p5/p6 show other stationary points (Δdecision 14–20). The entry says so. | Keep the sklearn twin with labels only. It fails (37 mismatches). |
| V0-n | `n-iter` | An exact integer (Python's `n_iter_[0]`). | A one-element list, Python's array shape, for V3's concatenation. |
| V0-o | S3, separable blobs against sklearn: equal support counts? | No. Labels are equal, and every row in exactly one of the two support sets has \|\|decision\| − 1\| ≤ 2·tol in both fits. sklearn at tol 1e-3 keeps a row at α 0.00115 that ours drops; at tol 1e-8 the sets are equal. | n_s equal, which fails on that margin row. |
| V0-p | Hyperparameters that pass as exact reals but convert to 0 or ±inf (10⁻⁴⁰⁰, 10⁴⁰⁰, float32 1e39) | Check after converting: the flonum, and for float32 X the float32 value, must be finite and positive (C, tol; gamma at least 0) or finite (coef0). The shim checks the same in T, and a `'scale` γ that is not finite in T. | Check the given value only, as before; the shim then runs C = +inf or tol = 0. |

### The refusals

`svc-fit` refuses in this order, every message prefixed "svc-fit: ", all `exn:fail:cuml`.

| step | where | refusal |
|---|---|---|
| 1 | Racket | X not a float32 or float64 device-matrix |
| 2 | Racket | y's kind (`y-kind/who`) |
| 3 | Racket | the hyperparameters, in `svc-params` order: kernel (`'precomputed` not supported), degree, gamma, coef0, C, tol, cache-size, max-iter, nochange-steps; gamma, coef0, C and tol after converting to a flonum and, for float32 X, to float32 |
| 4 | Racket | sample-weight not a device-vector or #f |
| 5 | Racket | X has no rows, then y's length is not X's rows (`y-rows/who`) |
| 6 | Racket | not exactly two classes |
| 7 | shim | C, tol, coef0 and a numeric gamma not finite (C, tol: not positive) in X's dtype; `require_index`, then no rows or no columns |
| 8 | shim, then Racket | sample-weight: length, finite, negative; then a class with no row of positive penalty fl_T(C·wᵢ). The shim returns that class's code in `empty_class` and fits nothing; Racket raises with the label from `classes`. Then, for every kernel, the first row whose fl_T(C·wᵢ) is not finite: "sample-weight: row i: C*w overflows T; lower #:C or rescale the weights". The weights are on the device, so Racket does not form the product. |
| 9 | shim | X not finite |
| 10 | shim | a row's squared norm past the bound ("rescale X") |
| 11 | shim | `'scale` on X of zero variance, or a resolved gamma not finite in X's dtype |
| 12 | shim | the kernel bound (V0-k) |
| 13 | shim | `require_cache`: "cache-size: X MiB overflows the kernel cache's index for n rows; pass at most M" (U9). Fit only: at predict cache-size has no cache-index check, since `svcPredict` sizes its kernel tile n_batch × n_support and builds no `raft::cache::Cache` |
| 14 | shim | no support vectors (V0-c) |
| 15 | shim | the U1 stall |

`svc-predict` and `svc-decision-function` add, in the shim, before `svcPredict` allocates:

| step | where | refusal |
|---|---|---|
| P1 | shim | the result's cache-size not positive, on the double ("cache-size: expected a positive value, got v"), then not finite in X's dtype; a positive value that narrows to 0 is accepted (one row per batch) |
| P2 | shim | `require_predict_tile`: "X: the kernel tile for n rows against m support vectors overflows an int index; predict on at most k rows at a time". The tile is `svcPredictX`'s n_batch × n_support (`svc_impl.cuh:244-257`, mirrored in T by `predict_tile_elements`); cuVS's `KernelOp` views it through an int index (`sparse_util.cuh:59`), and cuVS's own `kernel_matrices.cu` is not in the store (only the `libcuvs-cu13-26.8.1` binary), so its 64-bit-ness is unverified and the tile is held to int32. A batched tile is at most buffer/sizeof(T) elements (2²⁸ at the 1024 MiB default) or one row of support vectors, so the default never trips it |

### Measured on the branch

- O1: the rebuilt model's decisions and labels are bit-identical to cuML's own in 16 of 16 cases (4 kernels × 2 dtypes × 200×4 and 3000×12).
- R1: the worst |D̂ − F|/B over the law grid is 0.032 (float32 poly); linear 0.015/0.022, poly 0.032/0.025, rbf 0.015/0.013, sigmoid 0.021/0.022 (float32/float64).
- K2, the balance bound. In exact arithmetic SMO keeps Σᵢ yᵢαᵢ = 0: each pair update moves αᵢ and αⱼ by amounts whose signed sum is 0. In the dtype each update rounds each of the two new α once, an error of at most u·Cᵢ, so after n-iter updates |Σ dualᵢ| ≤ 2u·n-iter·maxᵢ Cᵢ; a host check that sums the n_s returned duals in the dtype adds γ_{n_s}·Σ|dualᵢ|. K2 is |Σ dualᵢ| ≤ 2u·n-iter·maxᵢ Cᵢ + γ_{n_s}·Σ|dualᵢ|, in both arms and both dtypes. The spec's relative bound (2⁻²² and 2⁻⁵⁰ of Σ|dual|) was measured on unweighted fits and is not a law: the weighted arm broke it in 3 of its 144 cases (2.20× in float32 linear 120×3 seed 3 C 1). On the grid (both arms, both dtypes, 288 fits) the worst |Σ dualᵢ| over the bound is 0.035 (weighted float64 linear 120×3 seed 3 C 1); float32's is 0.027.
- D2, the cache size. Not bitwise, and not rounding: the cache changes the SMO path (U8). A 1 MiB cache gives another fit than 1024 MiB in 96/96 cases (120×3, 300×4, 1000×8 × 4 seeds × 4 kernels × 2 dtypes), 100 MiB in 32/96; max |Δdecision| 0.020 (linear, poly, rbf), 6.6 (sigmoid), max |Δdual| 0.117, every fit with K3 ≤ 0.9995 tol. 1024 and 4096 MiB agree bitwise in all 96. D2 is: caches of 1024 and 4096 MiB give bit-identical fits; 1 and 100 MiB fits pass K. A cache-size whose `raft::cache::Cache` index overflows int32 is refused (U9).
- T2, `'scale` against Python cuML's `_gamma`: bitwise in float32 on both blob fixtures and breast cancer, and in float64 on 2000×10 and breast cancer. Float64 300×4 is 1 ulp above Python's (CuPy's `var()` sums in another order), so T1 there runs with our gamma passed to Python as a number (the spec's §7 item 1); with Python's own gamma it was bitwise too.
- T2 is a law, not a table of departures (V1 fix round). Python's `_gamma` is 1/(d·`X.var().item()`), CuPy's variance reduced in the dtype; ours is a double two-pass variance rounded once to the dtype (*svm-gamma*). Over 200 random dyadic float32 matrices (300/442/2000 × 4/10) the two differed in 96, each by exactly one float32 ulp; regression 2000×10 float32 is one of them. This is a difference, not a bug in either: CuPy's reduction order cannot be matched bitwise. The twin records Python's variance and T2 is that our γ is 1/(d·v) for a v within one ulp of the dtype of it; where the γs differ T1 runs at our γ.
- Poly degree 40 in float64 (40×3 blobs, γ 1, coef0 1) passes the kernel bound and fits (n-iter 253, n-support (7 4), 0.2 s): U1 is not reached.

## Decisions recorded in leg V1 (#169): epsilon-SVR

Probed on the 3090 Ti against libcuml 26.8.0, Python cuML 26.08.00 and sklearn 1.8.0, base e9a13f1. V1-a..V1-h were ruled as recommended on #169.

### The probes the decisions rest on

**Q1. Ownership.** Probe q1: 4 kernels × 2 dtypes × (200×4, 3000×12).
- `svrFit` fills the same `SvmModel<T>` as `svcFit`. It sets `n_classes = 0` and `unique_labels = nullptr`, and allocates nothing else.
- Predict is `svcPredict(..., predict_class = false)`, as in Python's `_predict`.
- V0's path (copy into raft regions, `svmFreeBuffers`, rebuild with `support_idx`/`unique_labels` null) gives predictions bit-identical to cuML's own struct in **16/16** cases.
- `svrFitX` is the same `SmoSolver` with `n_train = 2n`. The kernel cache is keyed on n rows, so V0's `require_cache(cache, n)` applies unchanged.

**Q2. The dual.**
- The solver works on β = (α, α*) with labels yc = (+1ⁿ, −1ⁿ), and:
  - f_i = ε − y_i + g_i and f_{n+i} = −ε − y_i + g_i, where g_i = Σ_j dual_j·k(x_j, x_i);
  - I_up / I_low as in C-SVC over the 2n variables;
  - it stops when max_{I_low} f − min_{I_up} f < tol (`SmoBlockSolve`, first-iteration diff).
- `CombineCoefs` gives `dual_i = fl(α_i − α*_i)`. Support vectors are the rows with dual ≠ 0, in ascending order (16/16).
- Python's `dual_coef_` is 1 × n_s with this sign (positive where y lies above the tube). `intercept_` is b, and predict is Σ dual·k + b. Python's `n_support_` is an int, and `n_iter_` is a plain int (not a one-element array as for SVC).
- **Reconstruction is sound.** From dual alone, take α̂ = dual⁺ and α̂* = dual⁻. For ε ≥ 0, the gap of (α̂, α̂*) is at most the gap of the solver's (α, α*): removing min(α, α*) from both only adds to I_up values ≥ ones already there, and only removes members. So the host KKT law needs only the returned attributes.
- **Measured** (q2, 288 fits): 4 kernels; sizes {100×3, 500×8, 2000×16, 6000×10}; 3 seeds; C ∈ {0.1, 1, 10}; ε 0.1; noise 0.3. Recomputed in float64 on the host.

| dtype | max gap/tol | max gap/tol at n ≤ 500 | max K4 viol/tol | max \|dual\|/C − 1 | max K2 ratio |
|---|---|---|---|---|---|
| float64 | 0.9998 | 0.9997 | 0.744 | 0 | 0.0043 |
| float32 | **2.765** (linear 6000×10 C 10, 677k iters) | 1.072 | 1.93 (same fit); 0.711 at n ≤ 500 | 7.45e-8 | 0.0156 |

- The ε arm (q2_eps, ε ∈ {0, 0.01, 0.5}, 100×3 and 500×8, 432 fits) stays within the same envelope: f64 gap ≤ 0.9992, f32 ≤ 1.066, K2 ≤ 0.018. No fit had zero support vectors.
- In float32, the drift between the solver's accumulated f and an exact recomputation grows with n-iter. A drift-derived bound (γ_1025·Kmax·2·n-iter·C) is vacuous, about 10⁴. So float32's bound is a measured envelope pinned to the grid's sizes, as V0 did (V1-g).

**Q3. Targets.**
- y reaches `svrFit` in T; Python converts it to X's dtype.
- `svrFit` with NaN or ±inf in y fits silently: n_s 270 and 273, finite predictions (U10). Python refuses ("Input y contains NaN / infinity").
- |y| + ε past T's range (f32 y 3e38, ε 1e38) overflows f's initialisation: b = +inf, silently (U13).
- A constant y, or one row, has no support vectors and gives b = y (see Q4).
- **Scale law, exact.** fit(X, 2ˢy, ε·2ˢ, C·2ˢ, tol·2ˢ, the same numeric γ) = 2ˢ·fit, bit for bit: dual, b, support, n-iter and predictions, in **48/48** cases (4 kernels × 2 dtypes × 3 sizes × s ∈ {−3, 4}, q6).
  - Scaling only y and ε is not a law: |Δ| is up to 115.
- **Shift law, not bitwise** (0/48). |pred(y + c) − c − pred(y)| ≤ 0.0021 (linear), 0.0030 (poly), 0.00084 (rbf), 0.067 (sigmoid), for c ∈ {½, 64}.

**Q4. epsilon** (q3, q7).
- **ε 0:** fine (n_s 300).
- **ε < 0:** runs silently in `svrFit` and in Python (n_s 270). sklearn refuses it.
- **ε NaN or ±inf, or f32 1e39 (which narrows to inf):** n_s 0, b NaN, NaN predictions (U11). Python cuML accepts NaN and inf ε.
- **ε 1e30:** n_s 0 with b = −0 instead of mean y (U11).
- **f32 1e-50:** narrows to 0 and is bitwise the ε = 0 fit.
- **The no-support predicate is exact.** Let P be the rows with fl_T(C·wᵢ) > 0, and D = fl_T(max_P fl_T(−ε − yᵢ) − min_P fl_T(ε − yᵢ)) (that is, range_P(y) − 2ε in T). Then n_s = 0 ⟺ D < fl_T(tol). This held in 216/216 fits at ε = (range − tol)/2 ± 0..4 ulps × 2 dtypes × 6 seeds × {linear, rbf}, and with a zero-weight extreme row excluded (q8).
- **The intercept of a zero-SV fit.** b = −mean of f over 2n = mean(y). This is outside the optimal interval [max y − ε, min y + ε] when y is skewed. At ε = range/2·1.0001: b = −0.0238 (mean y), while the interval is centred on −0.1326 with half-width 6e-5·range. sklearn gives −0.1326 (U12).

**Q5. V0's refusals re-probed on `svrFit`** (q3: 300×4 rbf, a subprocess per case, 240 s timeout).

| case | `svrFit` | V0 check |
|---|---|---|
| C 0, −1, NaN | silent n_s 0, b = mean y | applies unchanged (U3) |
| C +inf | **30.0M iterations, 136 s (f32)**; 5.0M, 59 s (f64) | refused in Racket (finite C) |
| tol 0 | **no return in 240 s** in either dtype (V0's SVC threw after 14 s / 37 s) | applies unchanged (U1); refused before the fit |
| cache −1 | throws "Cache size should not be negative" | unchanged |
| cache 16384 (f32) or 1e6 (f64) MiB | bad_alloc of 2⁶⁴ − 16384 bytes (U9) | `require_cache(cache, n)` unchanged |
| poly degree 40, γ 1, coef0 1; γ 1e30 | throws "Working set has already been initialized!" (U1) | kernel bound and stall rewrite unchanged |
| γ −1 | **f64 as well as f32**: b 2.3e7 / 1.4e7, n_s 300 | refused (U4 widens to both dtypes) |
| max_iter 0 | n_s 0, b mean y | max-iter ≥ 1 already |
| NaN or inf in X | n_s 2, b −0, NaN predictions (U2) | unchanged |
| X·1e18 (f32) | constant predictions (U5) | unchanged |
| all weights 0 | n_s 0, b mean y; Python refuses | refused (V1 message) |
| 5 weights −1 | silent n_s 269 (sklearn agrees) | refused, V0-i |
| one weight 1e38, C 10 (f32) | C·w = inf: silent fit, n_s 272 | `first_infinite_penalty` unchanged |
| 1 row | n_s 0, b = y; Python refuses (fewer than 2 rows) | caught by the Q4 predicate |
| 2 rows, 1 feature, identical rows | fine | — |

**Q6. Determinism and twins.**
- 3 repeats at 5000×10 (f32/f64 × linear/rbf) give 1 distinct result each (q4).
- Cache 1024 and 4096 MiB agree bitwise in 24/24 (3 sizes × 4 kernels × 2 dtypes). 100 MiB at 1000 rows and 1 MiB take other paths (U8): Δpred up to 0.014 (0.25 for sigmoid), every fit with gap ≤ 1.006 tol.
- **Python cuML** equals raw `svrFit` bitwise in 16/16 (dual, support, b, n_iter, predictions and `_gamma`).
- **sklearn** (q5, our resolved γ, tol 1e-3), max |Δpred| on the training rows:

| fixture | linear | poly | rbf | sigmoid |
|---|---|---|---|---|
| dyadic 300×4 | 6.5e-4 | 2.5e-3 | 7.0e-4 | 4.7e-4 |
| dyadic 2000×10 | 5.5e-3 | 1.06e-2 | 1.2e-3 | **24.4** |
| diabetes, X and y standardised | 8.1e-4 | 9.4e-4 | 2.3e-6 | 5.6e-6 |

- Support sets differ only on the tube's edge. Every row in exactly one of the two sets has ||yᵢ − pᵢ| − ε| ≤ **2.36e-3** in both fits (poly 2000×10). sklearn at tol 1e-8 is no closer.

**Q7. Weights** (q6, 24 cases: 4 kernels × 2 dtypes × 120/300/400 rows).
- C_i = fl_T(C·w_i), copied to both halves (`InitPenalty`).
- All weights 1 ≡ no weights, bitwise in 24/24.
- Zero weights against deleted rows: supports equal in 24/24, duals bitwise in 19/24, |Δpred| ≤ 1.07e-3 (linear, poly, rbf) and 1.85e-3 (sigmoid).
- Integer weights 1–3 against repeated rows: |Δpred| ≤ 3.76e-3 (linear, poly, rbf); sigmoid 37.8 (V0-m).
- The weighted gap is ≤ 0.998 tol.

### The decisions

| id | question | recommendation | alternative |
|---|---|---|---|
| V1-a | One result struct for svc and svr, or two? | **Two:** `svr-result` with its own fields, sharing `apply.rkt`, `svm_fit.hpp` and the apply entry. Predicates stay meaningful (`svc-predict` refuses an svr fit), and V0's names don't change. Cost: the five kernel fields are repeated. | One `svm-result` with `classes #f` for SVR. Fewer structs, but every accessor and refusal must branch on the kind, and it breaks V0's public names. |
| V1-b | The apply entry's name, now that svr uses it | Rename `cuml_svm_svc_apply(_job)` to `cuml_svm_apply(_job)` (internal; census line updated). V2 and V3 use it too. | Keep `svc_apply` and call it from svr. |
| V1-c | A fit with no support vectors (span ≤ 2ε + tol: constant y, one row, large ε) | **Refuse before the fit**, with the exact predicate (216/216). This keeps V0-c, every refusal precedes the fit, and it avoids U12's out-of-interval b. | (i) Python's intercept-only model with b = mean(y): bitwise twin, but K4 fails (U12), it needs zero-row regions, and predict has to skip `svcPredict`. (ii) The same with the midpoint b (sklearn's), departing from Python's bits. |
| V1-d | `n-support`, and other Python attributes | An exact integer (Python's `n_support_`; sklearn's is a 1-array). No `epsilon` field: predict does not need it. `coef_` (linear only), `fit_status_` and `shape_fit_` are omitted, as in V0; `coef` for both svc and svr is a follow-up. | Omit `n-support` (it is the length of `support`), or add `coef`. |
| V1-e | ε validation | Refuse ε < 0 and non-finite, after narrowing, as sklearn does (V0-i's principle; U11). | Python's permissiveness. |
| V1-f | The y bound | max\|y\| + ε ≤ `most_kernel_value<T>` (most/4), leaving room for the kernel sum in f. | Refuse only when fl_T(\|y\| + ε) overflows. |
| V1-g | float32 K3 bound | Keep V0's 2·tol, pinned to the grid's n ≤ 500 (measured 1.072), and record that f32 linear 6000×10 at C 10 reaches 2.77 (f drift over 677k updates; a derived bound is vacuous). | A larger grid with a measured ~3.5·tol bound, at much higher test cost. |
| V1-h | y's form | A device-vector of X's dtype, as the linear and MBSGD regressors take. | Also a host list of reals. |

### The refusals

`exn:fail:cuml`, "svr-fit: …", in this order.
Racket, before any native call:
1. `X: expected a device-matrix of float32 or float64, got ~e` (`float-matrix`).
2. `y: expected a device-vector, got ~e`, then `y: expected dtype ~a (X's), got ~a` (the MBSGD regressor's messages).
3. The hyperparameters, in table order, as `svm-settings/who` does for svc:
   - kernel, degree, gamma, coef0, C, tol;
   - **`epsilon: expected a nonnegative finite real, got ~e`** (`nonnegative-value/who`), then `epsilon: ~a overflows float32` (`narrowed/who`, not `#:positive`);
   - cache-size, max-iter, nochange-steps.
4. `sample-weight: expected a device-vector or #f, got ~e`.
5. `X: expected at least 1 row, got 0`, then `y: expected ~a elements, got ~a` (`y-rows/who`).

Shim, before `svrFit` allocates:

6. C, tol, coef0 and a numeric gamma as V0, after narrowing to T. Then `epsilon: expected a value finite in T, got v` when fl_T(ε) is not finite or ε < 0.
7. `require_index("X", n, d)`, `require_some` rows and columns, then y's length (`vector_data`).
8. `y: element i: expected a finite value, got v` (`require_finite_elements`) (U10).
9. sample-weight:
   - `checked_weights` (V0's finite and negative messages);
   - **`sample-weight: no row has positive weight`** when Σ fl_T(C·wᵢ) = 0 (`penalty_total`);
   - V0's C·w overflow message.
10. `require_finite("X")`, then the row-norm bound (V0).
11. **`y: element i: |y| + epsilon can overflow T; rescale y`** when max|yᵢ| > fl(`most_kernel_value<T>` − ε), the bound its row search uses (U13, V1-f).
12. `'scale` zero variance and γ narrowing, the kernel bound, and `require_cache(cache, n)` (V0, unchanged).
13. **No support vectors, decided exactly** (Q4): over the rows of positive penalty, if `svr_initial_gap<T>` < fl_T(tol), refuse with `y: the targets of positive weight span less than 2·epsilon + tol, so the fit has no support vectors; lower #:epsilon or #:tol`. This also refuses one row and a constant y (V1-c).

After the fit (backstops):

14. n_s = 0: V0's message.
15. The U1 stall: V0's rewrite.

`svr-predict`:
1. `result: expected an svr-result, got ~e`.
2. X's dtype must be the fit's (V0-l).
3. The column count.
4. The shim's apply checks P1/P2 and the predict bounds (V0, unchanged).

## Decisions recorded in leg V2 (#170): precomputed kernels

Probed on the 3090 Ti against libcuml 26.8.0, Python cuML 26.08.00 and sklearn 1.8.0, base a94cc7a. V2-a..V2-i were ruled as recommended on #170. Upstream supports precomputed kernels natively: kernel code 4 takes the V0/V1 path, with no custom Gram matrix and no linear-kernel trick.

### The probes the decisions rest on

**Q1. Upstream support (source references).**
- **C++:** `ML::matrix::KernelType` is `{LINEAR, POLYNOMIAL, RBF, TANH, PRECOMPUTED}` (`include/cuml/matrix/kernel_params.hpp`).
- **Fit:** `svcFitX` and `svrFitX` (`svc_impl.cuh:160-169`, `svr_impl.cuh:58-67`) skip the cuVS kernel when the kernel is PRECOMPUTED. They build `SmoSolver(..., is_precomputed)`.
  - `KernelCache` reads tiles straight from X, which must be the n×n matrix (`kernelcache.cuh:560-566`, `702-724`).
  - The square tile is K[ws, ws]. The batch tile is K[i, ws_j], where row i is the f-index.
  - `Results::CollectSupportVectorMatrix` stores no support vectors (`results.cuh:149-152`). The result has `support_matrix.data = nullptr`, `nnz = -1` and `n_cols = n`.
- **Predict:** `svcPredictX` (`svc_impl.cuh:237-310`) skips the `n_cols` assert. It gathers K[test, support_idx[j]] from the m×n rows, then runs the same gemv.
- **Python:** `svm_base.pyx:332` maps `'precomputed'` to PRECOMPUTED, and `:103-107` gives `support_vectors_` shape (0, 0). `svc.py:378`/`svr.py:156` refuse a non-square matrix ("Precomputed kernel matrix must be square, got shape (50, 40)"). Predict checks `n_features_in_` (= n): "X has 40 features, but SVC is expecting 50".
- **sklearn:** the same contract. `support_vectors_` is (0, 0), and the messages are "Precomputed matrix must be a square matrix…" and "X has 50 features, but SVC is expecting 80".

**Q2. Fit semantics.** Upstream stores no support vectors. Predict needs **all n columns**: it indexes them by `support_idx`, as sklearn does. We match that m×n contract.

**Q3. γ, degree, coef0.**
- Python ignores them in the fit, but computes `'scale'` on the kernel matrix (`_gamma` = 1/(n·Var K)). A constant matrix raises ZeroDivisionError.
- Python accepts γ −1, degree −2, degree 2.5 and coef0 NaN with precomputed. sklearn refuses all four (parameter validation is independent of the kernel) and accepts the constant matrix (`_gamma` 0.0).

**Q4. Ownership.** Probe p1: svc and svr × 2 dtypes × (200, 3000) rows of dyadic X·Xᵀ.
- After the fit: `support_matrix.data` is null, `nnz` −1, `n_cols` n, and `support_idx` is set. svr has `n_classes` 0 and null labels.
- A struct rebuilt from copies of `dual` and `support_idx`, with data null and the original already freed, predicts **bit-identically to cuML's own in 8/8**. It still does with `n_cols = 0` (8/8): predict never reads `n_cols` for kernel 4.
- Python cuML equals the raw fit bitwise in 8/8: dual, support, b, n_iter and decisions.

**Q5. Edge cases.** Probe p3: 300×4, a subprocess per case, 240 s timeout.

| case | upstream |
|---|---|
| NaN off the diagonal | silent: same n_s and b, non-finite predictions (svc). Python and sklearn refuse ("Input X contains NaN") |
| NaN on the diagonal; ±inf | silent: another fit, non-finite predictions |
| one entry asymmetric (+1) | fits silently |
| strongly asymmetric (K + ½·N(0,1)) | f32 svc and svr: **no return in 240 s**. f64 svc: silent fit (53,726 it). f64 svr: **abort** (status 134, U1's "Working set has already been initialized!"). In-process f32 svc also hit U1 |
| −X·Xᵀ (negative definite); a random symmetric indefinite matrix | fits (n_s 244 / 180, finite). One stationary point, as sigmoid is (V0-m) |
| K·1e36 (f32) or K·1e306 (f64) | no return in 240 s |
| **K·1e30** (passes the overflow bound) | **no return in 240 s, both dtypes**: tol is absolute, and f ~1e31 cannot resolve 1e-3 |
| constant matrix, zero matrix | fit: svc n_s 284, b 1.0; svr n_s 276 |
| cache 100 MiB and 4096 MiB | bitwise the 1024 MiB fit |
| cache 1 MiB | another path (it 467 against 446): U8 holds |

- **Symmetry check cost (p6).** An unfused CuPy `K != K.T` takes 64 ms at n = 10⁴ and 92 ms at n = 3·10⁴; max\|K\| takes 11 ms and 46 ms. A precomputed fit at n = 10⁴ takes 1.6 s, so an O(n²) check is negligible.
- **GEMM Grams are symmetric.** Every Gram in p2 was bitwise symmetric (40/40), including CuPy GEMM X·Xᵀ of non-dyadic data at 300 and 2000 rows.
- **Predict index overflow (p5, U14).** With a 64-row training matrix and predict rows m = 4·10⁷ (m·64 > 2³¹ − 1), raw `svcPredict` dies with cudaErrorIllegalAddress. The control at m = 10⁶ is correct. The fit tile (`kernelcache.cuh:723`) uses the same int index (`src_row + src_col·n_rows`), so n ≥ 46341 overflows it too; that is from reading the source, not run.

**Q5, which V0/V1 refusals still apply:**

| V0/V1 refusal | with `'precomputed` |
|---|---|
| C, tol, coef0 and numeric γ narrowed to T; degree | applies (V2-b) |
| `require_index`, rows, columns | applies; n·n ≤ 2³¹−1 also keeps U14 out of the fit |
| codes, two classes, empty class, weights, C·w overflow | applies |
| X finite | applies (U16) |
| row squared norms; `'scale` zero variance and γ narrowing; the kernel bound | **replaced** by the symmetry check and the matrix bound (V2-c, V2-e); γ is not resolved |
| `require_cache(cache, n)` | applies: `KernelCache` is still built (`kernelcache.cuh:385-398`) |
| svr: y finite, y bound, ε | applies |
| **Z, the no-support predicate** | **holds exactly: 108/108** (p4: 2 dtypes × 6 seeds × ±4 ulps at ε = (range − tol)/2). f's initialisation and the first gap never read K |
| the no-SV backstop; U1 rewrite | applies |
| predict: cache P1, tile P2 (`require_predict_tile`) | applies: the tile is n_batch × n_s, and thrust's `n_elems` is int |
| predict: row norms and kernel bound | **replaced** by the kernel-rows bound |

**Q6. Laws (p2: 160 fits; p4; p7).**

Precomputed fit compared with the native kernel at the same γ (2 seeds × {300×4, 2000×10} × svc/svr):

| Gram | f32 bitwise | f64 bitwise | max \|Δpred\| |
|---|---|---|---|
| linear, dyadic X, host Gram (exact) | **8/8** | **8/8** | 0 |
| linear, dyadic X, CuPy GEMM | **8/8** | **8/8** | 0 |
| linear, N(0,1) X, GEMM | 6/8 | 6/8 | 1.1e-3 / 5.7e-14 |
| poly (γ ¼, degree 2, coef0 1), host | 3/8 | 0/8 | 0.010 / 0.011 |
| rbf (γ ⅛), host | 8/8 (dyadic) | 0/8 | 6e-4 / 1.1e-3 |
| sigmoid | 0/8 | 0/8 | 1.1 / 2.7 (not PSD, V0-m) |

- The supports differ in 4/8 poly cases, so for poly and rbf **duals are not comparable; decisions are**.
- **KKT on precomputed Grams (p7).** 288 fits: 4 Gram kinds × {120×3, 300×4} × 3 seeds × C ∈ {0.1, 1, 10} × svc/svr(ε 0.1) × 2 dtypes, checked against the matrix as given.

  | dtype | max gap/tol | max violation/tol |
  |---|---|---|
  | f32 | 1.011 | 0.684 |
  | f64 | 0.9993 | 0.738 |

  This is V0/V1's envelope.
- **sklearn `kernel='precomputed'`** on the same matrix in f64 (p4), max \|Δpred\| on the training rows:

  | fixture | svc linear | svc rbf | svr linear | svr rbf |
  |---|---|---|---|---|
  | 300×4 | 3.6e-3 | 1.6e-3 | 5.7e-4 | 8.3e-4 |
  | 2000×10 | 8.0e-3 | 9.3e-4 | 2.4e-3 | 9.1e-4 |

  Support sets differ by ≤ 4 rows, and svc labels agree 16/16.

### The refusals

`exn:fail:cuml`, prefixed `svc-fit: ` or `svr-fit: `, in this order.

Racket, before any native call (V0/V1's steps, with one insertion):
1–4. Unchanged. `'precomputed` passes step 3; degree, γ and coef0 are still checked there (V2-b).
5. `X: expected at least 1 row, got 0`, then, for `'precomputed` only, **`X: expected a square kernel matrix, got ~ax~a`**, then `y-rows/who`.
6. svc: two classes.

Shim, before `svcFit`/`svrFit` allocates (`require_gram_bounds` for kernel 4):

7. Narrowing (V0, unchanged); `require_index("X", n, d)`; rows and columns; **the same square message** (memory backstop: upstream reads n columns).
8. svc codes and empty class, or svr ε and y finite; then the weight steps (V0/V1, unchanged).
9. `require_finite("X")` (V0's message, U16).
10. **`X: element (i, j) is a but element (j, i) is b; a kernel matrix must be symmetric`**: the first i < j in row-major order (`first_asymmetric`; values compared with `!=`, so −0 equals 0) (V2-c, U17).
11. svr: V1's y bound (unchanged).
12. **`X: the kernel matrix can overflow T (bound B); rescale X or lower #:C`**, when B = max\|Kᵢⱼ\| · W > `most_kernel_value<T>`. W is V0's weight term: n·fl_T(C), or `penalty_total`. No γ is resolved, so a constant matrix is accepted (V2-e).
13. `require_cache(cache, n)` (unchanged).
14. svr: the exact no-support predicate Z (unchanged).
15. After the fit, the backstops: no support vectors; the U1 rewrite (unchanged).

Predict (`svc-predict`, `svc-decision-function`, `svr-predict`):
1. The result type.
2. X's dtype is the fit's (read from `dual-coef`).
3. `X: expected ~a columns, got ~a` against `n-features-in`: V0's message, now for every kernel.

Shim, kernel 4:
- **Views:**
  - `support-vectors: expected none for kernel 4`, when it is given;
  - for kernels 0-3, `support: expected none for kernel 0..3`;
  - `support` is int32 of `dual-coef`'s length n_s ≥ 1.
- P1 (cache), then `require_index("X", m, n)` (U14), then P2 (tile).
- `require_finite("X")`.
- **`support: element k: expected an index below n, got v`** (`first_outside`; U15).
- **`X: the kernel rows can overflow T (bound B); rescale X`**, when max\|K_test\|·Σ\|dualⱼ\| > `most_kernel_value<T>`.

### The decisions

| id | question | recommendation | alternative |
|---|---|---|---|
| V2-a | Predict needs n, which no field holds when `support-vectors` is #f | Add a last field **`n-features-in`** to `svc-result` and `svr-result` (Python's and sklearn's `n_features_in_`). It is set for every kernel, and `checked-columns/who` reads it, with the same message. This breaks V0's struct arity; V0 is on master, and the repo has no release tags | `shape-fit` (n, d) as Python's `shape_fit_`; or a field set only for `'precomputed` |
| V2-b | degree, γ, coef0 with `'precomputed` | Validate as given (V0-i; sklearn does), never resolve or use. `gamma` is `#f`; degree and coef0 are stored as given. A constant matrix is accepted | Python's: compute `'scale` on the matrix and record it. It refuses a constant matrix (ZeroDivisionError) and records a meaningless γ |
| V2-c | A non-symmetric matrix | **Refuse it exactly** (step 10, O(n²), about 0.1 s at n = 3·10⁴ against a 1.6 s fit at 10⁴). Upstream stalls or aborts on a strong asymmetry (U17); GEMM Grams were bitwise symmetric in 40/40 | Document it as Python and sklearn do (and then keep the column copy), or refuse beyond a tolerance |
| V2-d | Column-major copy of the n×n matrix | **None**: by V2-c, the row-major matrix is its own column-major reading, which saves n²·sizeof(T) (8.6 GB at n = 46340 f32). H3 pins that upstream does not write it | Copy as for X (twice the memory), which keeps the fit independent of V2-c |
| V2-e | The overflow bound | Fit: max\|Kᵢⱼ\|·ΣCᵢ ≤ `most_kernel_value<T>`. Predict: max\|K_test\|·Σ\|dual\| ≤ the same. This is the linear bound, with \|⟨x, x′⟩\| replaced by max\|K\| | Finite only (K·1e36 then spins) |
| V2-f | Deposit layout for kernel 4 | Three regions (support, dual, intercept), and `support-vectors` `#f` in Racket | A zero-row n_s×0 region as Python's (0, 0); V0-c avoided zero-extent regions |
| V2-g | The predict entry | One `cuml_svm_apply` with a `support` view (V1-b's single entry); kernel 4 refuses support-vectors, kernels 0-3 refuse support | A separate `cuml_svm_apply_precomputed(_job)` |
| V2-h | A matrix whose scale defeats the absolute tol (K·1e30 spins) | Document it, and file a follow-up for a convergence predicate (u_T·max\|K\|·ΣC vs tol), which would also cover V0's X scale | Refuse now with a heuristic bound (not exact, so not a law) |
| V2-i | #170's law, "the same duals and intercept within tol" | Strengthen it to **bitwise** on matrices exact in the dtype (G1/G2, 16/16), and state the poly and rbf comparison on decisions (N), since their supports differ (4/8) | Duals within tol: false for poly and rbf, vacuous for exact linear |

Non-PSD matrices are documented only (as V0-m for sigmoid); checking for them needs an eigendecomposition.

## Decisions recorded in leg V3 (#171): multiclass svc and class weights

Probed on the 3090 Ti against Python cuML 26.08 and sklearn 1.8.0, base bd595a7. k ≥ 3 is p binary fits through V0's entry, which gains row selection and class weights; the loop, the order, the vote and the result layout are Racket's.

### The probes the decisions rest on

- **What Python does.** `_fit_multiclass` wraps sklearn's `OneVsOneClassifier` or `OneVsRestClassifier` (on host arrays) around clones of the binary `SVC`, which see the labels 0/1. The outer `SVC` exposes `support_` (concatenated; OvO re-aligned to rows of X, int64; OvR int32), `intercept_`, `n_iter_`, `classes_`, `class_weight_` (float64, length k), `n_classes_` and `fit_status_`; `n_support_`, `dual_coef_`, `support_vectors_` and `_gamma` raise AttributeError.
- **The decision.** `'ovo'` is n×k float64, exactly `_ovr_decision_function(raw >= 0, raw, k)`; `'ovr'` is n×k in X's dtype, the raw per-class decisions. Python never returns the n×p pairwise values, the opposite naming to sklearn's `decision_function_shape`.
- **γ `'scale`.** Per binary fit, on that fit's rows (OvO pairs on 300×4: 0.05292, 0.04830, 0.04118; every OvR estimator 0.04670).
- **Ties.** Predict takes the first maximum for both shapes. A pair votes for its second class where its decision is ≥ 0, −0.0 included.
- **Composition.** Python multiclass is bitwise the composition of raw binary fits on the class subsets: 64/64 on decision, predict and support (k = 3 300×4 and k = 10 2000×10, both dtypes, four kernels, `'scale` and `'auto`, both shapes); intercepts and n_iter too (k = 3).
- **`'precomputed`.** OvO raises "Precomputed kernel matrix must be square" (U19); OvR is bitwise. Slicing G[rows, rows] gives exactly linear OvO's bits on dyadic rows.
- **Class weights and sample weights.** A dict reaches each binary estimator, which re-applies it to its 0/1 labels (U20); `'balanced` is recomputed per binary fit (U21); `sample_weight` is ignored for k ≥ 3 (U22).
- **Against sklearn.** Ours (per-fit γ, global class weights) agrees with sklearn `SVC` (break_ties False) on held-out labels 0.9675–1.0 at k = 3 and 0.9825–0.995 at k = 10; with one global γ passed, ≥ 0.995.
- **Memory.** 20000×32 float32, k = 10: one pair fit 1041 MiB, Python OvO 1044 MiB, OvR 1108 MiB, a binary fit on all rows 1105 MiB. The fits run one after another, so the peak is about one binary fit's.
- **The fold.** w′ᵢ = fl_T(double(wᵢ)·c_{yᵢ}) matches Python 36/36 bitwise on binary fits; folding in T with fl_T(c) fails 6/18 float32 weighted cases.
- **Exact laws.** Weights × 2ʲ with C × 2⁻ʲ: 48/48 bitwise; a weight vector of ones is bitwise no weights: 24/24.

### The decisions

| id | question | ruling |
|---|---|---|
| V3-a | where a binary fit's rows are selected | the binary entry gains n-classes, negative, positive and class-weight, gathers rows on the device into V0's column copy (G[rows, rows] for kernel 4) and maps support back to rows of X; the loop, order, vote and layout stay in Racket |
| V3-b | class weights across binary fits | global, as sklearn's `SVC`: a row's multiplier is its class's for the whole fit, `'balanced` counts all n rows |
| V3-c | `'scale` γ at k ≥ 3 | per binary fit, as Python |
| V3-d | `#:sample-weight` at k ≥ 3 | honoured; each binary fit takes its rows' weights |
| V3-e | hash keys naming no class | sklearn's rule, shared with logistic regression: refused only alongside a missing class |
| V3-f | the result for k ≥ 3 | a new `svc-multiclass-result` holding binary `svc-result`s; `svc-result` keeps V0's arity |
| V3-g | the estimators' classes | `'(0 1)`, Python's `classes_`, for both shapes |
| V3-h | decision shape and dtype at k ≥ 3 | Python cuML's: n×k, float64 for ovo, X's dtype for ovr |
| V3-i | where the vote runs | the host, in Racket flonums in numpy's order |
| V3-j | two existing messages | "y: expected at least two classes, got one (~e)" and "result: expected an svc-result or svc-multiclass-result, got ~e"; every other binary message is V0's |
| V3-k | `decision-function-shape` at k = 2 | validated at every k |
| V3-l | Python's concatenated attributes, sklearn's libsvm layout | neither stored |
| V3-m | a `class-weight` field on binary `svc-result` | no; the binary arity stays V0's |

### The refusals

`exn:fail:cuml`, prefixed `svc-fit: `, in this order.

1–5. V0's steps 1–5.
5a. `decision-function-shape: expected 'ovo or 'ovr, got ~e`, at every k.
5b. `class-weight: expected #f, 'balanced or a hash from labels to positive finite reals, got ~e`; a value is refused unless its flonum is finite and positive.
6. `y: expected at least two classes, got one (~e)`.
6a. The hash against the classes through `class-weights/who`, with logistic regression's messages; then `class-weight: class ~e: ~a rounds to 0 in float32` for a value whose float32 is 0 (V0's message for `#:C`), and `class-weight: class ~e: C*~a rounds to 0 in ~a; raise #:C or the weight` for a hash or `'balanced` multiplier c with fl_T(fl_T(C)·fl_T(c)) = 0, the device's C·w with no sample weight, so the shim's empty-class code (named `sample-weight`) cannot come from class weights alone.
7+. The estimators in order, each V0's steps 7–15 on its rows, plus `class-weight: row i: the weight times its class weight overflows T; rescale the class weights`; an empty class is V0's message naming the lowest empty class (`'ovr` checks the class before the rest); a penalty overflow takes the prefix `class-weight:` when only class weights were given. A refusal raised by a sub-fit names rows of X and ends `; fitting class A against class B` or `; fitting class A against the rest`.

The shim refuses a bad problem before any allocation: `n-classes: expected at least 2`, `positive: expected a class code below n-classes`, `negative: expected -1 or a class code other than positive`, and a class-weight view whose length is not n-classes or whose value is not finite and positive.

Predict and the decision function: `result: expected an svc-result or svc-multiclass-result, got ~e`, then V0's column, dtype and intercept checks on every estimator before any decision. A zero-row X gives a 0×k decision and no labels.

The `svc-multiclass-result` constructor refuses, prefixed `svc-multiclass-result: `, a label kind, shape or class list (k ≥ 3) outside its contract, `classes: expected a list of labels of the result's label kind, got ~e` (as `svc-result`'s guard, prefixed `svc-result: `; `classes-of-kind?`), an estimator count other than the shape's, `estimators: expected svc-results, got ~e`, `class-weight: expected k flonums, got ~e` and `n-features-in: expected an exact positive integer, got ~e`. `svc-result` lives in `svc-result.rkt` so the guard can read it.

### Measured on the branch

- **M8.** 72/72 trials bitwise against Python cuML on decision, predict, concatenated support, intercept and n-iter: per dtype, k = 3 (300×4) and k = 10 (2000×10) × four kernels × `'scale`/`'auto` × ovo/ovr, plus the k = 3 linear and rbf kernel matrices × both shapes. `'scale` γ per estimator is within two roundings of Python's variance, not one: in k = 10 ovo, two float32 pairs and one float64 pair sit 2 ulps from 1/(d·v) at CuPy's `X.var()` of about 4000 elements, in every kernel, since γ does not depend on it (our variance is double two-pass, rounded once). Where the γs differ the fits are compared against Python fitting with our γ.
  - **Spec dispute, for the owner.** T2 says one rounding; k = 10 2000×10 ovo needs two, in both dtypes. γ does not depend on the kernel, so it is every kernel of that fixture and shape. Measured (fix round 1): float32, 2 of 45 pairs at −2 ulps of v (our γ 0.012685126209974735 against 1/(d·v) = 0.012685124675394432), the rest at 0 or ±1; float64, 4 of 45 pairs at ±2 ulps (fix round 2, every pair measured: round 1's count stopped at the first failing check). The orchestrator kept ±2 ulps for these (`variance-ulps-departures` in `private/svm-multiclass-twin.rkt` names each pair: float32 pairs 9 and 27, float64 pairs 3, 5, 12 and 28, in `binary-problems` order); every other pair and trial is held to ±1 ulp. The alternative, an exact oracle mirroring CuPy's pairwise variance, was not built.
- **M9.** Held-out label agreement with sklearn `SVC` is 1.0 on every row (k = 3 and 10; linear, poly, rbf; `'scale` and sklearn's γ passed); the thresholds stay 0.95 and 0.99. Worst \|Δ decision\| where the votes agree: linear 6.34e-3, poly 3.66e-3, rbf 1.00e-3, all at k = 10; the bounds are 1.3e-2, 7.4e-3 and 1.6e-3.
- **M15.** With `'balanced` and with {0: 0.5, 2: 3.0}, agreement is 1.0 on every row (threshold 0.98); the worst \|Δ decision\| is within the M9 bounds (linear 6.34e-3, poly 3.36e-3, rbf 8.9e-4).
- **M17.** Device memory returns to baseline after ovo, ovr, `'balanced` and `'precomputed` rounds (fit, decision, predict) and after three refusals, one of them at the second pair, after the first estimator's deposit.
- **The host vote (V3-i)** at m = 10⁵, k = 10 (45 pairs): `ovo-scores` 88 ms, `first-maxima` 12 ms, `list*->device-matrix` of the m×k result 304 ms.

## Decisions recorded in leg N0 (#118): exact nearest neighbours

Upstream is libcuml 26.8.0 (`cpp/src/knn/knn.cu`) with cuVS 26.8.1, Python cuML 26.08.00 and
sklearn 1.8.0, probed on the 3090 Ti. The owner's rulings Q-N1..Q-N6 stand; N0-a..N0-s were
ruled as recommended.

### 0. Probe results

**Q1. Metrics.** Python's `VALID_METRICS["brute"]` (dense) has 17 names over 11 DistanceTypes:

| canonical (Racket) | Python aliases | DistanceType (code) | returned value |
|---|---|---|---|
| `'euclidean` | `l2` | L2SqrtExpanded (1) | true distance (the sqrt), within 1 ulp of √ŝ |
| `'sqeuclidean` | | L2Expanded (0) | squared distance |
| `'manhattan` | `l1`, `cityblock`, `taxicab` | L1 (3) | |
| `'chebyshev` | `linf` | Linf (7) | |
| `'minkowski` | `lp` | LpUnexpanded (9), with `metric_arg` = p as a float | |
| `'canberra` | | Canberra (8) | 0/0 terms count as 0 |
| `'cosine` | | CosineExpanded (2) | 1 − cos; can be −1.2e-7 |
| `'correlation` | | CorrelationExpanded (10) | |
| `'inner-product` | `inner_product` | InnerProduct (6) | the inner product, **largest first** |
| `'haversine` | | Haversine (13) | needs exactly 2 columns |
| `'jensenshannon` | | JensenShannon (15) | √(½Σ p ln(2p/(p+q)) + q ln(2q/(p+q))), **rows not normalised** |

- **Rows are not normalised for Jensen–Shannon.** On unnormalised rows the result differs from scipy's by 0.19; on rows that sum to 1 it matches to 5.4e-7.
- **Not accepted for dense brute force.** Python refuses braycurtis, jaccard, hellinger, hamming, dice, russellrao and kldivergence. Raw cuVS throws for 11, 14 and 19, and returns NaN or constants for hellinger, kl, hamming and russellrao.
- **The Minkowski rewrite (Python `fit`).**
  - p = 1 becomes manhattan, p = 2 becomes euclidean and p = ∞ becomes chebyshev. Otherwise `effective_metric_params_ = {"p": p}`.
  - The rewrite changes the numbers: minkowski p = 2 is bitwise L2SqrtExpanded and differs from Lp(2).
  - Aliases are not normalised: `effective_metric_` stays `"l2"`.
- **Python defaults:** n_neighbors 5, algorithm `'auto'`, metric `'euclidean'`, p 2, plus radius 1.0, algo_params, metric_params and n_jobs.
- **Where sklearn differs.**
  - The default metric is `'minkowski'`. At p = 2 its distances are the same.
  - `'auto'` picks a tree; the search is exact either way.
  - p must be > 0, and sklearn has leaf_size.
  - Distances are computed in float64.
  - sklearn has no `inner_product` and no `jensenshannon`.
- **Python `'auto'` is not always brute force.** It picks RBC when there are 2 or 3 columns, the metric is euclidean, l2 or haversine, and √n ≥ k (probe: 400×2 → `rbc`). See N0-m.
- **Fitted attributes:** `n_samples_fit_`, `n_features_in_`, `effective_metric_` and `effective_metric_params_`.

**Q2. float64.**
- Python converts on the host when given numpy input: numpy's `astype` keeps subnormals.
- On device (CuPy) input it uses CuPy's `astype`, which **flushes float32 subnormals to ±0**.
  - Probe p15: 1e-40 becomes 0.0 and −1e-45 becomes −0.0.
  - The L1 distances then differ (1.6e-40 against 0).
- Python with float64 input is bitwise equal to raw search on numpy-rounded rows, for all 11 metrics (p14).
- cuVS kernels keep subnormals: L1 on 1e-39 data gives subnormal distances. Squares underflow, so sqeuclidean gives exactly 0.

**Q3. Precision.** L2 and cosine are computed as ‖x‖² + ‖y‖² − 2x·y in float32 FP32, not TF32.
- **Derived bounds and their measured worst ratio.** Measured on 4 seeds × {2000×4, 4000×32, 1000×300, 3000×64} × {uniform, 100 + N(0,1), clustered (5 centres, σ 1e-3), integers 0..3}, k = 10. Here u = 2⁻²⁴, γₖ = ku/(1 − ku) and η = 2⁻¹⁴⁹.

| metric | ε for one pair (in selection space) | worst ratio measured |
|---|---|---|
| sqeuclidean, euclidean (on s = ‖x−y‖²) | γ_{d+3}(‖x‖+‖y‖)² + (d+2)η; euclidean value law \|D̂² − s\| ≤ ε + 4u(s + ε) | 0.30 |
| manhattan | γ_{d+1}·s₁ | 0.35 |
| chebyshev | u·s∞ | 0.50 |
| minkowski, p ≥ 1 | γ_{d+4}·s_p + (dη)^{1/p} | 0.74 (p ∈ {1.5, 3, 8}); p = 100 needs the η term (error 0.353 against a bound of 0.362) |
| canberra | γ_{d+3}·s_c | 0.40 |
| cosine | γ_{d+4} (absolute) | 0.68 |
| correlation | γ_{2d+6}(ρ_xρ_y + ρ_x² + ρ_y²), ρ = ‖x‖/‖x − x̄‖ | 0.12 (without the conditioning factor: 1.0e5) |
| inner-product (on −x·y) | γ_d·Σ\|x_i\|\|y_i\| + dη | 0.45 |
| jensenshannon (on J) | γ_{d+4}Σ(p\|ln(p/m)\| + q\|ln(q/m)\|) + 2uΣ(p+q); value law \|D̂ − √J\| ≤ √ε + 2uD̂ | 0.19 |
| haversine | 2⁻¹⁹ absolute, on fixtures whose neighbours lie within π/2 (measured, 8× the 2.4e-7 seen) | — |

- **Measured set differences against the exact top-k.**
  - Continuous uniform data: at most 2 of 4000 rows differ, for every metric.
  - Integer grid: 1067 to 2788 rows differ, all from exact ties.
  - Clustered data under L2: 4000 of 4000 rows differ, because ε is much larger than the cluster gaps.
  - Offset data: 823 rows under L2 and 751 under cosine.
  - **The set law (R2) held in every case, with 0 violations.**
- **Exact on integer data** (digits, every partial sum below 2²⁴):
  - sqeuclidean, manhattan, chebyshev and inner-product equal the exact values bitwise;
  - euclidean is within 1 ulp of √s, so it is not correctly rounded.

**Q4. Ties and determinism** (p5, p6; 6 shapes × 2 data kinds × 4 metrics, 5 repeats in each of 2 processes).
- **Distances repeat bitwise in 48 of 48 configurations,** within a process and across processes.
- **Indices repeat bitwise whenever there are no ties and k ≤ 100.**
- **Indices do not repeat in two situations** (2 to 5 distinct results out of 5 runs):
  - L2 on integer-grid data, at every k;
  - every metric at k = 1000.
- **Index sets are equal, but tie order is not:** within groups of equal distance the order is not by index (301 of 312 groups mixed), and which tied rows fill the last places is not the lowest indices (0 of 198).
- **Python cuML against the raw call** is bitwise on distances and indices (p10, p14).
- **Against sklearn on digits** (float64 copy of the float32 rows):
  - max |ΔD| is 1.9e-6 for grid queries and 3.1e-4 for off-grid euclidean;
  - set differences are all exact ties (0 unexplained, 8 metrics × 2 query kinds).
- **Permuting the training rows** keeps every pair's distance bitwise, for all 11 metrics at d ∈ {3, 16, 64}.
- **Symmetry D(x, y) = D(y, x)** is bitwise for manhattan, chebyshev, minkowski and canberra at every d. It is not bitwise at d = 64 for sqeuclidean, euclidean, cosine and inner-product, nor for Jensen–Shannon at any d.
- **An exact shift by 1024** on dyadic data is bitwise for manhattan, chebyshev and minkowski. L2 moves by up to 70.2 in squared distance at d = 64.

**Q5. Self-exclusion.**
- **Python's rule:** search k+1 neighbours. If any row has an exact 0 at column 1, a kernel swaps self to column 0 in rows where self is present. Then column 0 is dropped unconditionally.
  - On data offset to 1000 with 16 columns, **self is kept in 7 of 2000 rows (cosine) and 4 of 2000 rows (correlation)** (U-N1).
  - Self is absent from the k+1 search in 1994 of 2000 rows under L2 on that data: cancellation clamps many distances to 0, so they tie with self.
- **sklearn's rule:** it zeroes the diagonal, removes self by index, and drops column 0 when self is absent.
- **The computed self-distance under L2 is always exactly 0 or −0.** Under cosine it reaches 2.4e-7, and under correlation 3.9e-6.
- **Duplicates.** Both libraries keep a duplicate of a point as its neighbour at distance 0.
- **k = n − 1** returns every other row, in both libraries.
- **k = 0 in Python's self mode** searches one neighbour, reads out of bounds, and returns shape (n, 0) (U-N2).
- **Our rule (N0-g),** checked in p17 on 3 data kinds × 4 metrics:
  - self is never kept;
  - under L2, correlation and L1 the distances equal a search with row i deleted, bitwise;
  - **under cosine they do not** (35 of 40 rows differ), so the deleted-row comparison is a referee law, not a bitwise one.

**Q6. Raw `brute_force_knn` edge cases** (one subprocess each; ctypes aborts on a C++ throw, which `translate_exceptions` turns into a catchable error):

| case | behaviour |
|---|---|
| k = 0 | throws "l2Knn: k must be > 0" |
| k = −1 | throws, from `checked_mul` |
| k = n | fine |
| k > n | **silent**: pads with index −1 and distance FLT_MAX |
| empty X | cudaErrorInvalidValue |
| one row | fine |
| 0 columns, 0 query rows | throws |
| NaN or inf in X | **silent**: the row is never returned |
| NaN in the query | **silent**: index 4294967295, distance 1.8e19 |
| X·1e19 under L2 (‖x‖² > FLT_MAX) | **silent**: index 4294967295 |
| X·1e37 under L1 | fine |
| X·1e20 under cosine | all NaN |
| X·1e-25 under L2 | all distances 0, so the indices mean nothing |
| X·1e-25 under cosine | NaN |
| cosine with a zero row | NaN |
| correlation with a constant row | −inf |
| correlation with d = 1 | all NaN |
| haversine with d ≠ 2 | throws "requires 2 dimensions" |
| haversine on ×100 data | fine |
| jensenshannon with negative entries | NaN |
| Lp with p = 0 | inf |
| Lp with p = −2 | 0 |
| Lp with p = NaN | NaN |
| Lp with p = +inf (raw) | 1.0 everywhere |
| Lp with p = 1e-3 | inf |
| Lp with p = 60 | finite for the nearest neighbours |
| inner product on X·1e19 | inf |
| k = 1024, 1025, 2048, 4096, 16384 (n = 20000) | fine |

**Q7.** Results are an m×k float32 matrix and an m×k int64 matrix, both row-major. Python's `return_distance=False` returns the indices only; the distances are computed anyway.

### 3. Refusals, in order (`exn:fail:cuml`, "nearest-neighbors-fit: …")

**Racket, at fit:**
1. `X: expected a device-matrix of float32 or float64, got ~e`.
2. The hyperparameters, in table order:
   - `n-neighbors`: `bounded-count/who` (1 to 2147483647).
   - `algorithm`:
     - `algorithm: '~a is not supported yet; use 'auto or 'brute` for `'ivfflat`, `'ivfpq` or `'rbc` (N0-o);
     - otherwise `algorithm: expected 'auto or 'brute, got ~e`.
   - `metric`:
     - `metric: '~a is spelled '~a here` for an alias: `l2`, `l1`, `cityblock`, `taxicab`, `lp`, `linf`, or `inner_product` (N0-c);
     - otherwise `metric: expected one of 'euclidean, 'sqeuclidean, 'manhattan, 'chebyshev, 'minkowski, 'canberra, 'cosine, 'correlation, 'inner-product, 'haversine or 'jensenshannon, got ~e`.
   - `p`:
     - `p: expected a real from 1 to 3.4028234663852886e+38, or +inf.0, got ~e`, checked whatever
       the metric, as sklearn does.
3. `X: expected at least 1 row, got 0` and `X: expected at least 1 column, got 0`.
4. `metric 'haversine: X: expected 2 columns (latitude and longitude in radians), got ~a`.
5. `metric 'correlation: X: expected at least 2 columns, got 1`.

**Shim, at fit** (steps 4 and 5 again, for a C caller; a float32 X is checked in place; a float64
X is checked for finiteness and squared norm in float64, then every check runs on its narrowed
copy, so kneighbors never refuses a result fit accepted):

6. `require_index("X", n, d)`, so n·d ≤ 2³¹ − 1 (N0-i).
7. `require_finite("X")`.
8. `require_bounded_rows("X")` against `squared_norm_bound<float>`, 2¹²⁵, whatever X's dtype. This also refuses every float64 value that would overflow float32.
9. The per-metric scans:
   - cosine: manifold's normless message, a squared norm of at least d·FLT_MIN;
   - correlation: `X: row ~a: expected a row that is not constant under correlation (centred squared norm at least ~g times its squared norm), got ~g`, at the threshold 4γ_{d+2} (N0-j);
   - jensenshannon: `X: row ~a, column ~a: expected a nonnegative value under jensenshannon, got ~g`;
   - minkowski with p > 2: `X: the sum of |x − y|^p can overflow float32 (bound ~g); rescale X or lower #:p`, when (2M)^p·d > `most_float/overflow_margin`, M the largest |x| (N0-k).

**kneighbors** ("nearest-neighbors-kneighbors: …"):
1. `result: expected a nearest-neighbors-result, got ~e`.
2. `X: expected #f or a device-matrix of float32 or float64, got ~e` (N0-f).
3. `X: expected ~a columns, got ~a`, then `X: expected at least 1 row, got 0`.
4. The count k, with k defaulting to the result's `n-neighbors`:
   - `bounded-count/who`;
   - with a query: `n-neighbors: expected at most ~a (the fitted rows), got ~a`;
   - without one: `n-neighbors: expected at most ~a (the fitted rows less one, without X), got ~a`.
5. Shim:
   - steps 7 to 9 on the fitted rows, named `result`, in both modes;
   - `require_index("X", m, d)` and `require_index("result", m, k + self)`;
   - steps 7 to 9 on the query, the Minkowski M taken over the query once narrowed (the fitted
     rows passed their own bound above, and (2M)^p·d grows with M).
6. After the search: `the search returned index ~a outside 0 to ~a` (N0-h).

### 7. Decisions (taken as ruled unless the owner overturns one)

| id | question | recommendation | alternative |
|---|---|---|---|
| N0-a | `kneighbors`: a family procedure, a generic, or both? | Family `nearest-neighbors-kneighbors` (the algorithm-prefix rule, like `kmeans-predict`) plus a generic `kneighbors` in `gen:neighbors` (`cuml/estimator`). N1's `kneighbors-graph` and N3's classifier and regressor implement the same generic. A bare `kneighbors` in the family would clash with the generic in `cuml/main`. | Bare `kneighbors` in the family over results only, with the estimator reached through `nearest-neighbors-model`. |
| N0-b | `#:return-distance?` | Drop it: always `(values distances indices)`. The distances are computed anyway, and a result count that varies with a keyword is not Racket style. | Keep it, returning the indices alone when `#f`. |
| N0-c | Metric spellings | The 11 canonical names (hyphenated `'inner-product`); the 7 aliases are refused with "is spelled". This follows UMAP's canonical-only precedent. | Accept all 17 of Python's names, with `effective-metric` keeping the alias. |
| N0-d | p's range | [1, +inf.0], checked for every metric. That makes p a true metric, and the Minkowski bound in R1 holds through subadditivity. | sklearn's (0, ∞), adding a d^{1/p}·2M overflow check; R1 has no bound below 1. |
| N0-e | Narrowing float64 | In the shim on the device, round-to-nearest-even with subnormals kept (numpy and `static_cast`). The twin sends numpy rows. No host round trip. | CuPy's flush-to-zero, which is what Python cuML does with device input. |
| N0-f | The query's dtype against the fit's | Accept float32 or float64 whatever the fit's input was. The model is float32, as Python's is. | Refuse a mismatch, like svc (V0-l). |
| N0-g | Self-exclusion rule | By index; when self is absent from the k+1, drop the (k+1)-th. This gives the k nearest over j ≠ i (S1–S4), and Python's U-N1 cannot happen. | Python's swap-and-drop-column-0 rule. |
| N0-h | Check returned indices | After the search, refuse any index outside [0, n). The cost is O(mk). It guards N3's label gathers against U-N4/U-N5-style corruption. | Trust the inputs refused in §3. |
| N0-i | Element limits | `require_index` on X (n·d), the query (m·d) and the result (m·(k+1)), each ≤ 2³¹ − 1, the repo's rule. It is conservative: cuVS uses int64 views. | Only what `brute_force_knn`'s `int` arguments need (n, d, m and k each ≤ int32). |
| N0-j | Correlation on nearly constant rows | Refuse a centred squared norm below 4γ_{d+2}·‖x‖², where the expanded denominator could reach 0 or below. | Refuse only exactly constant rows, accepting ±inf or NaN near them. |
| N0-k | Minkowski overflow for p > 2 | Refuse when (2M)^p·d > FLT_MAX/4. Underflow is accepted and covered by R1's (dη)^{1/p} term. | Accept inf distances. |
| N0-l | Result fields with N1 in mind | Python's public attributes plus `fit-method` and an `index` field (`#f` now), so N1 adds no field. | N1 adds `index`, which changes the constructor. |
| N0-m | `'auto` | Brute force, as Q-N5 says. The probe shows Python 26.08's `'auto` picks RBC for 2–3 columns (euclidean or haversine) when √n ≥ k; N1's spec should restate this for the owner. The twin passes `'brute`. | In N1, mirror Python's RBC rule. |
| N0-n | rkt-raft version | Stay on "0.2" (the pin is 36b118d). int64 device arrays exist there; N1 bumps to 0.3 for `device-csr-matrix`. | Bump in N0 so the stack's base carries it. |
| N0-o | Message for approximate algorithms | "not supported yet; use 'auto or 'brute", naming no leg (the V0-h precedent; the manual names no future work). | Name #119 in the message, as the brief suggests. |
| N0-p | Tiny or subnormal data | Accept it outside cosine, where `first_normless_row` refuses it. L2 distances may underflow to 0, and R1's η terms cover that. | Refuse rows whose squared norm is below FLT_MIN under every metric. |
| N0-q | `two_pass_precision` | Not offered (U-N3). The reference advises centring X. | A correct version: recompute the k candidates' distances in float64 and re-sort. |
| N0-s | Slightly negative distances (sqeuclidean −0.0, cosine −1.2e-7) | Return them as computed (TC is bitwise); R1 allows them. | Clamp at 0, which breaks the bitwise parity with Python. |

### Implementation notes

- The shim runs `require_shaped` (steps 4–5), then `narrowed_checked`: a float32 X runs steps 7–9
  (`require_rows` in `knn_checks.hpp`) before it is copied; a float64 X runs steps 7–8 in float64,
  then `require_rows` on its narrowed copy, named `X`. A strided or
  column-major view is first gathered in its own dtype (`strided_rows`), after `require_bound<2>`
  checks the view.
- A float32 row-major query is searched in place (§2 step 2); other queries are narrowed into
  scratch. The shim gtest `Query` checks the query is unchanged under every metric.
- kneighbors re-checks the result, since `struct-copy` can forge one: Racket re-runs the p check
  under `'minkowski` and passes the flonum it returns (0.0 under any other metric). The shim
  refuses a Minkowski p outside [1, FLT_MAX] at both entries (`searched_p` hands cuVS 0 under any
  other metric), haversine without 2 columns and correlation with 1, and runs `require_rows` on
  the fitted rows, named `result`, before any check on the query, in both modes. Every search
  pays the two passes of steps 7–8, plus one for cosine, correlation, Jensen–Shannon and p > 2
  Minkowski. Every site scans for M only when p > 2.

### Deviations from the spec

- **Oracle precision.** The spec asks for 128-bit bigfloat on the non-rational metrics. The
  oracle (`neighbors-oracle.rkt`) computes the rational metrics exactly (integers when the rows
  are integral, else rationals scaled by 2¹⁴⁹) and the rest (minkowski's p-th root, cosine's and
  correlation's square roots, Jensen–Shannon's logs, haversine) in double from exact sums. Each
  of those five bounds carries an explicit 2⁻⁴⁵ term (`slack`) for the double rounding, which is
  far below the float32 ε it is added to. Reason: the referee files must fit the suite's 45 s
  per-file budget, and a few double roundings (relative 2⁻⁵³ each) stay well inside 2⁻⁴⁵.
- **Reduced S and TS grids.** S runs every metric, but only sqeuclidean, euclidean, manhattan,
  cosine, correlation and inner-product on the full set (uniform 300×8, grid 200×4,
  offset-1000 400×16, 50 duplicated rows, k = n − 1); chebyshev, minkowski, canberra,
  haversine and Jensen–Shannon run S1–S3 on one 200-row case each (`rows-for`). TS runs every
  metric sklearn has, on the seed-1 referee cases with d < 64 at k = 7. Reason: the full grid
  exceeds 45 s per file.
- **Haversine past π/2.** §0's 2⁻¹⁹ holds only where the neighbours lie within π/2, but the grid
  covers the whole sphere and k = n. Beyond π/2 the oracle adds acos(1 − 2γ₁₆), the most an
  absolute error of γ₁₆ in h can move 2·asin(√h) (largest at h = 1); measured errors there
  reached 8× 2⁻¹⁹.
- **Fixtures the metrics accept.** Cosine and correlation fixtures drop the rows those metrics
  refuse (`usable`: zero rows; rows whose centred squared norm is below 8(d + 2)u of their squared
  norm), and S skips correlation on the offset-1000 data, where every row is refused. S5 skips
  inner-product, which ranks a row's duplicate behind any row with a larger inner product.
- **Jensen–Shannon NaN clamped to 0 (U-N10).** cuVS rounds J below 0 for near-identical rows
  and returns √J = NaN, ranked first. Inputs that could give a NaN are refused, so the shim
  replaces a Jensen–Shannon NaN distance with 0 after the search (`zero_nan`) and keeps cuVS's
  index order. The exact J there is within ε of 0, so R0 and R1 hold as written. TC compares D
  bitwise except where Python's D is NaN under jensenshannon; there ours must be exactly 0.

## Decisions recorded in leg N1 (#119): neighbour graphs and approximate search

Upstream is libcuml 26.8.0 with cuVS 26.8.1, Python cuML 26.08.00, sklearn 1.8.0 and rkt-raft
v0.3 (c2bc450), probed on the 3090 Ti. N1-a..N1-p were ruled as recommended. The leg is split
(N1-p): N1a is raft 0.3 and `kneighbors-graph` over brute force; N1b, stacked on it, adds the
ivfflat, ivfpq and rbc indexes, the native model and the `'auto` rule. This section records N1a.

### 0. Probe results (N1a)

**Q4. The graph in Python and sklearn.**

- Python's `kneighbors_graph` returns a CSR of shape (m, n_samples_fit): indptr is
  `arange(0, m·k+1, k)`, indices are I raveled in neighbour order (`has_sorted_indices`
  false), and data is D raveled, or ones. Data are float32, indices and indptr int32 (cupy
  downcasts; numpy input gives the same dtypes).
- Self mode (X = None) goes through `kneighbors()`: self is excluded and each row holds k
  entries.
- sklearn has the same layout with float64 data and int32 indices.
- raft 0.3's CSR takes int32 or int64 indptr and indices and float32 or float64 data; it needs
  neither sorted nor unique indices, and it keeps explicit zeros.

**Q5. raft 0.3 against the 0.2 pin (36b118d, an ancestor of v0.3).** The ABI stays 1 and every
change is additive. The one change in behaviour is raft #69: a native message is cut to its
first non-blank line. The python-twins environment is unchanged. cuml-lib is not on the
catalog, so `#:version "0.3"` has no catalog consequence.

### 1. Decisions (N1a)

| id | question | decision |
|---|---|---|
| N1-b | `struct-out` | Kept, with kneighbors' O(n·d) re-scan of the fitted rows. raft 0.3's `raft/unsafe` `with-array-views` binds an `rr_view` whose `void* data` is the array's device memory (`shim/include/raftrkt/array.h`, `rr_view`; `raft/unsafe.rkt`), so any native call can rewrite a result's X in place through `nearest-neighbors-result-X`, constructor or not. |
| N1-l | Graph layout | A `device-csr-matrix` of int32 indptr and indices and float32 data, rows in neighbour order, explicit zeros kept, nnz = m·k: Python's dtypes, bitwise. N0-i already bounds m·(k+1) and n·d by 2³¹−1. |
| N1-m | Entry point | `nearest-neighbors-kneighbors-graph`, and `kneighbors-graph` in `gen:neighbors` (optional). The kneighbors job gains an int32 `layout` (0 matrices, 1 connectivity, 2 distance; `graph-layout` in Racket); the graph layouts deposit through `raftrkt::deposit_csr` after `graph_of` range-checks the int64 indices and narrows them. |
| N1-n | raft 0.3 scope | The flake pin moves to c2bc450; cuml-neighbors-lib, cuml-lib, cuml-test and cuml-doc declare `("raft" #:version "0.3")`. #138's deletions stay in #138. |

### 2. Refusals (graph)

The graph refuses what kneighbors refuses, in the same order and under its own name, with
`mode: expected 'connectivity or 'distance, got ~e` after X's type. The shim refuses a layout
outside 0..2 before anything else.

Both searches refuse, in O(1) before the job, a result whose X is not a float32 device-matrix
(`result: X: expected a float32 device-matrix, got ~e`) of shape (n-samples-fit n-features-in)
(`result: X: expected shape (n d) (n-samples-fit by n-features-in), got (n′ d′)`). The shim
searches X's own rows while the graph takes its column count from n-samples-fit, so without it
a forged result either reaches raft's CSR check (an `exn:fail:raft` under
`deposit->device-csr-matrix`) or returns an m×n-samples-fit graph over X's rows.

**Known cost.** raft 0.3's `deposit->device-csr-matrix` re-scans indptr and indices
(`checked-csr`, `raft/private/csr.rkt`) in a blocking short call, though `graph_of` has already
range-checked every index and indptr is i·k by construction: an O(nnz) device read and a stream
sync on the Racket thread. raft 0.3 has no unchecked CSR adopter for a trusted native producer
(bkc39/rkt-raft#104).

### 3. Laws (N1a)

- **G1.** The graph equals kneighbors on the same result, X and k: indptr (0, k, …, mk), data
  bitwise D or 1.0, indices bitwise on uniform rows and up to ties on a grid; every metric, with
  and without X, both modes (`neighbors-graph-test`).
- **G2.** Shape (m, n) or (n, n), nnz m·k, float32/int32/int32, no self entry, a stored 0.0.
- **G3.** Python cuML's `kneighbors_graph(algorithm='brute')`: shape, dtypes, indptr and data
  bitwise, indices up to ties (Jensen–Shannon NaN as nn-twin); sklearn's distance graph
  referees ours by R0–R3, minkowski at p = 3 (`neighbors-graph-twin-test` and
  `neighbors-graph-twin-sklearn-test`, on the d = 3 seed-1 referee cases; one file ran past
  45 s). Self mode twins every metric but cosine, correlation and inner-product: Python's
  `_drop_self_edges` swaps zero distances into column 0 and drops column 0, so where a row's
  own distance is not the smallest it keeps itself or drops another row, and ours drops the
  row itself (N0-g, U-N1).
- **G4.** Every kneighbors refusal under the graph's name, and the mode rows
  (`neighbors-refusal-test`).
- **G5.** A graph call and a refused graph in the memory rounds (`neighbors-memory-test`);
  the graph adopts three buffers (indptr, indices, data), so `buffers-per-round` grows by 3.
- **G6.** `(kneighbors-graph e X)` equals the procedure (`nearest-neighbors-estimator-test`).

### 4. Decisions (N1b)

N1-a, N1-c..N1-k and N1-o as recommended in the N1 spec; N1-b came out **keep**:
`struct-out nearest-neighbors-result` stays, and so do N0's rescans of the fitted rows.

- **Index.** `index` is a `native-model` of kind `'ivfflat`, `'ivfpq` or `'rbc` (`#f` under
  `'brute`). The algorithm codes double as model kinds: brute 0, ivfflat 1, ivfpq 2, rbc 3.
  The fit job refuses, builds the index on the float32 copy, deposits the copy, then publishes
  the model; a throw before `publish_model` frees the index (gtest
  `AThrowBetweenBuildAndPublish`).
- **Model against result** (an addition to the spec's messages). Before any search,
  kneighbors and the graph check the result's index:
  - Racket: `index` is `#f` exactly under `'brute` ("~a: result: index: expected #f under
    'brute, got ~e"); otherwise `live-anchor/who`.
  - Native: "model: expected none under brute force, got a model anchor"; the kind
    ("model: expected a ivfflat model, got a rbc model"); then the model's n, d, metric
    and p against the result's: "result: expected the index's N rows of D columns, got
    N' by D'", "result: expected the index's metric code C, got C'", "result: expected the
    index's p P, got P'". No index metric is minkowski, so no fit reaches the p check
    today; it guards a future Lp index, and a gtest builds an Lp-shaped model to cover it.
    Last, the model records the device pointer of the copy it was built on and refuses a
    result whose X is any other matrix: "result: expected the rows the index was built on,
    got other rows of N by D" (review round 1, L1). The index keeps that copy alive (its
    release procedure holds X and drops it once the release job returns), so no later
    fit's copy can take its address while the index can be searched (review rounds 2 and
    3, L1).
- **rbc width.** rbc returns garbage rows past width 1024 (U-N20), so the fallback is at
  the lesser of ⌊√n⌋ and 1024, natively (`most_rbc_width`). The self-mode boundary at
  n ≥ 1025² is not tested end to end: a self search there deposits n × 1025 distances and
  indices, about 13 GB; gtest `RbcWidth` covers the query boundary at n = 1025² and the width rule.
- **ivfpq codes.** cuVS throws unless M times n-bits is a multiple of 8 (U-N21); Racket and
  the shim refuse it before the build, reading M #f as cuVS 26.8.1's `calculate_pq_dim`
  (`cuvs-pq-dim`, `cuvs_pq_dim`).
- **ivfflat cosine.** cuVS's ivfflat build refuses cosine on 1 column (U-N22); Racket and
  the shim refuse it first. The other `RAFT_EXPECTS` on the three build paths in cuVS 26.8.1
  are copied (empty X, nlist ≤ n, pq_bits 4 to 8, whole codes, rbc's metrics) or
  unreachable (internal invariants, a fresh index, kmeans' trainset ≥ nlist); n·d past
  2³¹−1 is refused by `require_index`.
- **ivfpq launch (U-N23).** An ivfpq search can throw `cudaErrorInvalidValue` from cuVS's
  JIT launcher depending on earlier calls in the process, so no refusal can see it. It
  reaches Racket as an `exn:fail:cuml` of kind `'cuda` named for the caller, the index
  stays releasable and the pool returns to its level. `neighbors-ivfpq-launch-test.rkt`
  and the raw IVF twin pin the five-step reproducer, each in a fresh process.
- **U-N15.** `rbc_build_index` `new`s its index before `build`, so a throw in `build` loses
  it. Every input `build` refuses (d > 3, metric, n) is refused first; the integer handle
  is owned by an `rbc_index` (which calls `rbc_free_index`) the moment the call returns. An allocation failure inside the
  build still leaks.
- **Refit.** The estimator's refit leaves the previous fit's index live (hdbscan's rule); the
  index goes with its result.

### 5. A5 recall bars

Each build's mean recall@10 against exact float64 distances (a hit within 1e-6 relative of
the k-th), 3 builds per setting; settings flat-default `{nlist 8, nprobe 2}` (ivfflat),
flat-16-4 `{nlist 16, nprobe 4}` (ivfflat), pq-default `{nlist 8, nprobe 3}` (ivfpq),
pq-16-8 `{nlist 16, nprobe 8}` (ivfpq).
Digits fits 1797×64 with every ninth row as a query; synthetic data fits 4000 rows and
queries 200 from the same draw.

| data | metric | flat-default | flat-16-4 | pq-default | pq-16-8 |
|---|---|---|---|---|---|
| digits | euclidean | .95 | .96 | .95 | .96 |
| digits | cosine | .94 | .96 | .91 | .91 |
| digits | inner-product | .83 | .90 | .92 | .96 |
| uniform 16 | euclidean | .68 | .75 | .76 | .89 |
| clustered 32 | euclidean | .99 | .99 | .88 | .89 |
| normal 8 | euclidean | .79 | .89 | .88 | .93 |

Re-measured on the Racket fixtures, 20 builds per setting: the minimum recall@10 (bar in
brackets). Every minimum clears its bar + 0.02 except clustered d and f, which are at
recall 1.0, the ceiling, against a bar of .99.

| data | metric | flat-default | flat-16-4 | pq-default | pq-16-8 |
|---|---|---|---|---|---|
| digits | euclidean | .983 (.95) | .995 (.96) | .988 (.95) | .996 (.96) |
| digits | cosine | .975 (.94) | .990 (.96) | .964 (.91) | .965 (.91) |
| digits | inner-product | .869 (.83) | .931 (.90) | .953 (.92) | .991 (.96) |
| uniform 16 | euclidean | .713 (.68) | .786 (.75) | .815 (.76) | .923 (.89) |
| clustered 32 | euclidean | 1.000 (.99) | 1.000 (.99) | .950 (.88) | .950 (.89) |
| normal 8 | euclidean | .830 (.79) | .928 (.89) | .903 (.88) | .959 (.93) |

## Decisions recorded in leg N2 (#120): the radius graph

The probes ran on a 3090 Ti against libcuml 26.8.0, cuVS 26.8.1, Python cuML 26.08.00 and sklearn 1.8.0.

### Probes (3090 Ti; libcuml 26.8.0, cuVS 26.8.1, Python cuML 26.08.00, sklearn 1.8.0)

**P1. What Python cuML offers** (`p1_surface.py`)
- **Surface.** Only `NearestNeighbors.radius_neighbors_graph(X=None, radius=None)`, with the constructor's `radius=1.0` as the default.
  - There is no `mode`: passing it raises `TypeError` "unexpected keyword argument 'mode'".
  - There is no `radius_neighbors`.
- **Non-rbc fits work.** brute, auto and ivfflat fits build a temporary RBC index per call. All four algorithms give the same nnz: 597 in query mode and 4440 in self mode.
- **Result dtypes.** A CuPy CSR with float64 data (`cp.ones`) and int32 indices and indptr (CuPy downcasts cuVS's int64).
- **Row order.** Query rows are unsorted (0 of 50 ascending). Self-mode rows come out sorted as a side effect of `setdiag(0)` then `eliminate_zeros()`.
- **Metrics.** Anything other than l2 or euclidean is refused: haversine (even on an rbc fit), manhattan and cosine all get "doesn't support metric=…". minkowski at p 2 is accepted.
- **Radius values.**
  - radius ≤ 0 is refused.
  - NaN is accepted and returns an empty graph (U-N26).
  - inf, 1e20 or anything ≥ 3.0370004e9 returns garbage (U-N25).
- **Dimensions.** On brute fits, d = 1, 3, 4 and 8 are all accepted.
- **Self mode.** Self is excluded by index, and duplicates are kept: with 10 duplicated rows, row 0 = `[10]` and row 10 = `[0]`.

**P2. Upstream** (`knn.hpp:76-105`, `knn.cu:206`, cuVS `ball_cover.cuh:313-342`, `registers.cuh:567-700, 1306-1420`)
- **Calling convention.** `rbc_radius_neighbors_graph` takes two calls:
  - The first passes `adj_indices=NULL`, `nnz=0` and gets int64 `adj_indptr[m+1]`.
  - The second fills int64 `adj_indices[nnz]`.
  - It returns no distances.
- **`eps_nn` checks.** It asserts `index.n == query.extent(1)` and an L2Sqrt metric, so haversine is unreachable.
- **Membership.** `dist <= eps2`, where `dist` is the unexpanded float32 Σ(q−x)² and `eps2 = eps*eps` in float32. A point exactly at the radius is in.
- **Pruning uses the build's expanded-L2 distances:** `R_radius`, `R_1nn_dists`, `lane_R_dist_sq <= (eps+R)²` and `cur_R_dist − min_warp_dist <= eps`. This is the source of U-N24.
- **Padding.** Lanes past `R_size` use the sentinel `float(INT64_MAX)` as their distance, which counts as in range once `eps2 ≥ 2⁶³`. This is U-N25.
- **Other details.**
  - Indices are cast to `uint32` (latent; `require_index` keeps n ≤ 2³¹−1).
  - The build is seeded (`RngState(12345)`).
  - There is no width limit, so U-N20 does not apply.
- **Cost.** At n = 10⁶, d = 2: build 0.02 s, self query 0.03 s, nnz 13.5 M. At 4·10⁶: 0.11 s and 0.24 s (`p5_det_time.py`).

**P3. Python cuML's membership against a float32 emulation** (`p9_emul.py`)
- The emulation is s = fl32(Σ fl32(fl32(q−x)²)) in column order, kept when s ≤ fl32(fl32(r)²).
- Python's set equals it exactly in 27 of 27 configurations: d 1–3 × {uniform, grid, dyadic} × 3 radii. That includes 26 679 pairs exactly on the boundary.
- Grid at r = √2: float32(√2)² < 2, so diagonal neighbours are out, both in Python and in the emulation.

**P4. U-N24, missed neighbours** (`p2_exact.py`, `p10_self.py`, `p11_small.py`)
- Python never returns a pair outside the emulated set (py_extra = 0 on every case).
- It does miss pairs:

| case | pairs missed (true pairs inside the tight band) | rows missing themselves |
|---|---|---|
| σ 1e-3 clusters, n 20 000, 500 queries, offset 0, r 1e-3 | 4 065 of 112 156 | 3/500 |
| same, offset 1000, r 0.1 | 194 731 of 548 417 | 86/500 |
| same, offset 1000, r 1e-3 | — | 419/500 (314 rows empty) |
| small case: n 4000, 200 queries, d 2, offset 1000, r 1e-2 | 25 146 of 100 212 | — |
| small case: d 1, offset 0, r 1e-3 | 2 135 of 50 784 | — |

- Uniform data at d 1–8: no misses.

**P5. U-N25, large radii** (`p4_huge.py`)
- The threshold is fl32(√INT64_MAX) = 3.0370004e9.
- At 3.037e9 the degrees are 400 = n, which is correct.
- At 3.0373e9 and above, the degrees are 768 > n, with 1 840 duplicates in 3 840 entries.

**P6. Inflate, then filter** (`p3_inflate.py`)
- eps_nn at r + δ, with δ = 2√γ_{d+3}·(M_X + M_Q), then keeping s ≤ e2, misses 0 pairs on all 12 cases.
- The candidates grow by up to 9.4 M of the 10 M pairs at offset 1000 (δ 3.09) and 5× at offset 0 (δ 0.0072).

**P7. Determinism** (`p5_det_time.py`, `p6_det2.py`)
- The same SHA-1 (`006889f693b4`) three times in one process and once in a fresh process.

**P8. Edge cases** (`p8_edges.py`)
- n = 1 and n = 2 work, and empty rows are returned.
- 50 identical rows in self mode give nnz 2450 = 50·49.
- On a grid, the boundary is inclusive.

**P9. sklearn** (`p7_sklearn.py`)
- Signature: `radius_neighbors_graph(X=None, radius=None, mode='connectivity', sort_results=False)`.
- The boundary is inclusive (≤).
- Self is excluded by index, and duplicates are kept.
- Distance mode stores explicit zeros: 6 of 10 entries.
- Rows are unsorted, and `sort_results` sorts them by distance.
- Data are float64 and indices int32. Every metric is accepted, haversine included.

**P10. U-N28, the empty landmark 0** (`n2-fix-r0`; compute-sanitizer memcheck on `rbc_build_index`)
- `compute_landmark_radii` reads `R_1nn_dists[R_indptr[1]−1]` = `R_1nn_dists[-1]` when landmark 0 owns no rows: "Invalid __global__ read of size 4 … 4 bytes before the nearest allocation". It faults only when those bytes are unmapped (1 in 16 to 1 in 40 RG1 runs).
- Duplicates empty it: RG1's d 1 grid self case, and 400 rows cycling 4 or 8 distinct values.
- So do distinct rows. Offset-clustered (σ 1e-3, 8 clusters, n 4000, duplicates removed): d 1 at offset 1000 in 5 of 5 seeds, d 2 at offset 100 in 1 of 5, none at offset 0 or d 3. Deduplicating the rows is not enough.
- An empty landmark i > 0 reads landmark i−1's last entry, in bounds. Its radius only gates the scan of its own rows (`registers.cuh` lines 101, 354, 491), which are none, so the wrong value is harmless.


### Refusals, in order (`exn:fail:cuml` kind `'logic`, "nearest-neighbors-radius-neighbors-graph: …")

**Racket side**

| # | condition | message |
|---|---|---|
| R1 | result is not a result | `result: expected a nearest-neighbors-result, got ~e` |
| R2 | X is not `#f` or a float matrix | the kneighbors message |
| R3 | bad mode | `mode: expected 'connectivity or 'distance, got ~e` |
| R4 | bad radius (the given one, else the result's, re-checked) | `radius: expected a positive finite real, got ~e`; `radius: expected a positive real representable as a nonzero flonum, got ~e`; `radius: ~a overflows float32`; `radius: ~a rounds to 0 in float32` |
| R5 | the result's X | as kneighbors (float32 device-matrix, shape `(n-samples-fit n-features-in)`) |
| R6 | X's columns, then its rows | as kneighbors |
| R7 | effective metric is not euclidean | `metric: the radius graph searches 'euclidean only, got '~a` |
| R8 | d > 3 | `result: X: expected at most 3 columns for a radius search, got ~a` |
| R9 | the index | `index-anchor` exactly as kneighbors: brute-index, not native, released, kind |

**Shim side**, in this order, with every refusal before any eps_nn call or index build:

| # | condition | message |
|---|---|---|
| S1 | layout not 1 or 2 | `layout: expected 1 (connectivity) or 2 (distance), got L` |
| S2 | metric code ≠ 1 | `metric: expected 1 (euclidean) for a radius search, got C` |
| S3 | radius is not finite and > 0, or its float32 rounding is 0 or inf | `radius: expected a positive finite real whose float32 rounding is positive and finite, got R` |
| S4 | algorithm and model | kneighbors' checks: none under brute, `use_model`, `require_model_matches` |
| S5 | the fitted rows | kneighbors' `require_rows`, then `result: expected at most 3 columns for a radius search, got D` |
| S6 | the query | staged, columns, `require_index`, `require_bounded`, `require_searchable` |
| S7 | r′² ≥ 2⁶³ (U-N25) | `radius: R plus the ball cover's rounding allowance A is at least 3037000448; lower #:radius or centre X` |
| S8 | after the counting sweep, nnz > 2³¹−1 | `radius: the graph would hold N entries, more than 2147483647; lower #:radius` |

- **Temporary index (U-N15).** It is built after S7. Its refusals (euclidean, d ≤ 3, n ≥ 1) were already made, and it is held by `rbc_index` (RAII).
- **Out of memory.** An allocation failure surfaces as raft's kind `'oom`, and nothing is held afterwards.

### Native algorithm (`radius.cpp`, `radius_graph.cpp`)

1. **Checks** S1–S7. S7 tests r′ = fl32(r) ⊕↑ `pruning_allowance`(M_X, d, r), (4√γ_{d+3} + 2⁻¹⁹)·M_X + 2⁻²⁰·r + 2⁻⁷⁰, M_X the fitted rows' largest norm (N2-s).
2. **Index:** the rbc model's own index under a shared `use_model` lock, else a temporary `built_rbc(x, EUCLIDEAN)`. `built_rbc` builds inside a `front_padded_window` (U-N28, N2-r).
3. **Pass 1** of `rbc_radius_neighbors_graph` over all m rows at r′, giving candidate counts (int64).
4. **Batching.** Split the rows into consecutive batches of at most `most_radius_candidates` candidates (a single row over the budget goes alone). For each batch:
   - rebase its indptr slice to 0;
   - run pass 2 on the sub-query;
   - count the kept pairs per row with the exact test (skipping j = i in self mode).
5. **Size check.** Exclusive-scan the kept counts to get the int32 indptr and nnz, then apply S8.
6. **Fill sweep.** Rerun pass 2 per batch and fill the int32 indices and float32 data: `__fsqrt_rn(s)` or 1.0f. If everything fit in one batch, reuse those candidates instead.
7. **Sort** each row ascending by column (a stable segmented sort).
8. **Publish:** `settle`, then `deposit_csr` (m × n).

### Laws (ids only here; test titles state the law)

**Oracles**
- **E (exact).** The float32 emulation with `flsingle`, in `private/neighbors-radius-oracle.rkt`: d = flsingle(q − x), s = flsingle(s + flsingle(d·d)), e2 = flsingle(r32·r32), r32 = flsingle(real->double-flonum radius), data = flsingle(flsqrt s). With float32 inputs, a double operation followed by `flsingle` is correctly rounded in each case.
- **X.** Exact rationals.
- **P.** Parity with Python cuML.
- **K.** Parity with sklearn.
- **N0ε.** N0's expanded-L2 bound, `exact-terms`.

**Fixtures** come from `neighbors-data` kinds (`uniform`, `grid`, `dyadic`, `duplicates`, plus the new `offset-clustered n d offset seed` with σ 1e-3 around 8 N(0,1) centres). They are built inside test bodies, never at module level.

| law | statement | oracle, bound | test file |
|---|---|---|---|
| RG1 | The graph equals the referee's CSR bitwise: indptr, indices (ascending) and data. Covers d 1–3 × {uniform, grid at r 1, √2, 2, dyadic at r ¼, ½, 1, duplicates} × both modes, with 200 queries on 2000 rows and self mode on 1000 rows. | E, exact | `neighbors-radius-referee-{1d,2d,3d}-test.rkt` (split by d, N2-p) |
| RG2 | RG1 on the U-N24 cases: offset-clustered n 4000 × 200 queries, d 1–3, offsets 0, 100, 1000, r 1e-3 and 1e-2, seeds 1 and 2; self mode at n 2000, d 2. | E, exact (Python misses up to 35% here, §0) | `neighbors-radius-offset-test.rkt` |
| RG3 | Every entry has exact d² ≤ r²(1+γ_{d+4}) + (d+2)·2⁻¹⁴⁹, and every non-entry has d² ≥ r²(1−γ_{d+4}) − (d+2)·2⁻¹⁴⁹. Distance data satisfy \|v − d\| ≤ γ_{d+2}·d + √((d+1)·2⁻¹⁴⁹). | X, those bounds | `neighbors-radius-law-test.rkt` |
| RG4 | Self mode never holds (i,i), and a duplicate row's twin is held. n = 1 gives an empty 1×1 graph. 50 identical rows at r 1e-3 give nnz 2450. | exact | law-test |
| RG5 | The graph is identical across fits `'brute`, `'rbc`, `'auto` (either resolution) and `'ivfflat` on the same X. | exact | law-test |
| RG6 | A float64 X and query give the graph of their float32 rounding, bitwise. | exact | law-test |
| RG7 | Permuting the fitted rows by π maps column j to π(j) (rows re-sorted). Permuting the query rows permutes the rows. | exact | law-test |
| RG8 | r₁ < r₂ implies G(r₁) ⊆ G(r₂). The (0, ε) radius over distinct rows gives an empty graph in query mode except exact matches. | exact | law-test |
| RG9 | Shape (m n) or (n n); dtypes float32/int32/int32; indptr non-decreasing; rows strictly ascending; data all 1.0 under connectivity and ≥ 0 under distance. | exact | law-test |
| RG10 | Consistency with the knn graph: on a brute fit, every j in kneighbors row i with D_ij + ε_ij < r (ε from N0ε as a distance) is in radius row i, and \|row i\| ≥ that count. | N0ε | law-test |
| RG11 | Python cuML (`algorithm` 'rbc and 'brute): Python's rows ⊆ ours on every case. They are equal on uniform, grid and dyadic (probed equal in 27/27). Shape equal; ours float32 1.0 against Python's float64 1.0. | P, exact sets | `neighbors-radius-twin-test.rkt` |
| RG12 | Upstream pins, as records, not parity: Python misses > 0 rows on offset-clustered seed 1, d 2, offset 1000, r 1e-2, and has degree > n at r 3.0373e9 (an upstream fix makes this fail and is noticed); ours equals RG1 there or is refused by S7. | P | twin-test |
| RG13 | sklearn (distance mode, float64 X): per row, the symmetric difference of column sets ⊆ RG3's band pairs; shared data within γ_{d+2}·d + 2⁻⁴⁵·d. | K, RG3 band | `neighbors-radius-twin-sklearn-test.rkt` |
| RG14 | Every refusal R1–R9 and S3, S7 in order, under the caller's name and kind `'logic`, in both dtypes. Forged results (shape, metric code, released index, other rows) are refused as under kneighbors. | exact messages | `neighbors-radius-refusal-test.rkt` |
| RG15 | S8 at n 46 342 self, radius 2 on uniform [0,1)²: 2 147 534 622 entries are refused, and the pool returns to its level. At n 46 341 it is accepted only by the gtest (the Racket test skips deposits that large). | exact | `neighbors-radius-size-test.rkt` |
| RG16 | Memory: 100 rounds of the radius graph in both modes (query and self, a brute fit with its temporary index, and an rbc fit) plus refusals R7, S7 and S8-lite; `buffers-per-round` +6 (two graphs × 3); refusals drop 0 buffers; pool and process flat. | exact counts | `neighbors-memory-test.rkt` |
| RG17 | Bitwise repeats within the process and across 2 fresh processes. | exact | `neighbors-determinism-data` configs |
| RG18 | `(radius-neighbors-graph e X)` equals the procedure. The params twin binds `radius` (drop it from `#:unbound`). | exact | `nearest-neighbors-estimator-test.rkt`, `neighbors-twin-test.rkt` |
| RG19 | The manual's examples (§4) evaluate to the pinned values. | exact | `neighbors-docs-test.rkt` |

**gtests** (`shim/neighbors/tests/radius_test.cpp`)
- `PruningAllowance`: the formula's values.
- `Sentinel`: refuses at fl32(r′)² ≥ 2⁶³ and accepts one ulp below.
- `FilterBitwise`: the device filter against a host emulation, including boundary pairs and subnormal underflow.
- `SelfDrop`.
- `BatchesAgree`: a budget of 7 candidates equals the unbatched result, and a row above the budget goes alone.
- `NnzLimit`: counts above int32 are refused before the output is allocated.
- `RowsAscending`.

**Timing.** Each file must stay under 45 s. RG1 and RG2 are split across two files because the Racket emulation is O(m·n·d). If a file runs over, split by d into `-1d`, `-2d` and `-3d` files (N2-p).

### Decisions (ruled as recommended on #120)

| id | question | recommendation | alternative |
|---|---|---|---|
| N2-a | Engine | Run rbc's radius search at r + δ, then filter with our exact float32 rule. It is exact (RG1, RG2), bitwise equal to Python where Python is right, and a strict superset where Python misses (U-N24). The cost is extra candidates on data far from the origin (up to dense at offset 1000). | Python's raw result: the RG1/RG2 law degrades to N0's expanded-L2 band, which is vacuous there (band 1.5 against r 0.1). Or our own brute radius kernel, which drops "over RBC". |
| N2-b | Fits not made with rbc | Build a temporary rbc index per call, as Python does. | Refuse "radius-neighbors-graph needs a fit with #:algorithm 'rbc". |
| N2-c | More than 3 columns | Refuse (R8, S5), per #120 and the epic. | Python's behaviour on non-rbc fits. eps_nn takes any d and was exact at d 4 and 8 in P2. |
| N2-e | `#:mode` | Offer `'connectivity` (the default) and `'distance`, as sklearn and `kneighbors-graph` do. Under N2-a the distances come free. | Connectivity only (Python cuML). |
| N2-f | `radius-neighbors` (ragged distances and indices) | Not in this leg: Python 26.08 has none, and the graph's rows carry the same data. | Add it, as sklearn's `return_distance` form. |
| N2-g | Where the default radius lives | A `radius` hyperparameter (1.0, Python's and sklearn's default) and a result field; `#:radius #f` on the call reads it. The constructor gains a field, which is not breaking since the result is unreleased. | A required `#:radius` on the call only. |
| N2-h | CSR dtypes | int32 indptr and indices with float32 data, as in N1-l. A graph of more than 2³¹−1 entries is refused (S8). | int64 throughout (cuVS's own), with no S8. The data could also be float64 (Python's `cp.ones`). |
| N2-i | Row order | Ascending column index, one sort per row: canonical, and what makes RG1 and RG7 bitwise. | Candidate order (Python's query mode), or sklearn's `sort_results` by distance as a keyword. |
| N2-j | Boundary rule | float32: fl32(Σ fl32((q−x)²)) ≤ fl32(fl32(r)²), with no contraction. This is Python's membership, bitwise. | sklearn's exact real d ≤ r, which needs a float64 recheck of near-boundary pairs. |
| N2-l | Candidate memory | Batch query rows to 2²⁷ candidates (1 GiB) over two sweeps. Peak memory is O(budget + nnz), and S8 is reachable without 17 GB of scratch. | Materialise every candidate at once (8 bytes each, one sweep; out-of-memory before S8). |
| N2-m | Radius ≥ 2^31.5 (U-N25) | Refuse (S7). | Clamp, computing the complete graph ourselves when r reaches the largest possible distance. |
| N2-n | Example count | Three live examples per search entry (§4), without adding rkt-raft's three-example rule to AGENTS.md. | Adopt the rule repo-wide in AGENTS.md. |
| N2-o | Guide chapter | None in N2. N5 (#123) owns "Neighbors" on digits (Q-N6), and digits' 64 columns cannot be radius-searched. | `guide/examples/neighbors.scrbl` now, on a 2–3 column set. |
| N2-p | `test-gpu-part` | It is absent at 4a52314 (it lives in `svm-oracle.rkt` on PR #178). Split by file, as N1 did. | Hoist it to a shared module now, which conflicts with the SVM stack. |
| N2-q | U-N16 (rbc kneighbors misses) | A follow-up issue: N2-a's allowance-and-filter approach could make rbc kneighbors exact too. | Do it in N2. |
| N2-r | U-N28 (the build reads before `R_1nn_dists`) | The orchestrator's ruling: make the stray read land on zeroed memory we own. The index's arrays come from the current device resource (raft's `device_container_policy`), not the handle, so `built_rbc` installs a zero-front-padding resource over it for the build only, under a mutex; buffers free through the copy of the resource they hold. Covers N1b's rbc fits too. | Refuse inputs that empty landmark 0 (not checkable before the build), deduplicate the rows (P10: not enough), or patch cuVS. |
| N2-s | Which norm sets δ | M_X, the fitted rows' largest norm, plus an absolute 2⁻⁷⁰. eps_nn's expanded-L2 values are the build's `R_radius` and `R_1nn_dists`, over fitted rows only; query–landmark distances use the unexpanded `EuclideanSqFunc`, whose relative error the 2⁻¹⁹·M_X + 2⁻²⁰·r slack covers wherever d(q, ℓ) ≤ r + 2·M_X. So one far query row neither densifies every row's candidates nor trips S7. 2⁻⁷⁰ covers squares on the subnormal grid, where the relative terms vanish. Fix round 1, after review; changes the spec's M = max(M_X, M_Q). | The spec's M = max(M_X, M_Q): a query row at 1.4e12 refuses a trivial graph by S7, and one at 1e6 makes every row's candidates dense. |

## Decisions recorded in the RAPIDS 26.12 bump (#194)

- **raft before a release.** The flake pins rkt-raft at d9b2ef1, whose ABI version is 2, but its
  `info.rkt` still says 0.3, as the published raft 0.3 does, whose ABI version is 1. Before any
  release here, rkt-raft needs a new version, and every `("raft" #:version ...)` in our `info.rkt`
  files (0.2 or 0.3 now) must name it: until then a catalog install can resolve to raft 0.3 and be
  refused at load by the ABI check.
- **k-means weights and transform.** `kmeans-transform` still gives squared distances and the inertia
  and score still rescale the weights to sum to n. Python cuML 26.12 now gives distances and uses the
  weights as given, as scikit-learn; the owner decides whether to follow.
- **Re-pinned values.** The guide's values, the 23 HDBSCAN clusters and the spectral labels that this
  bump changed were compared with Python cuML 26.12 on the same data, and match.

## Decisions recorded in leg E0 (#196): Treelite, nvForest and the ensemble scaffold

A fitted forest is a `treelite::Model*` that libcuml's own copy of Treelite
built. Python cuML serializes it with a second static copy, reloads the bytes
in the `treelite` wheel's library and notes that passing the handle itself
"only works if ABI compatible" (`randomforest_common.pyx`). E0 asked whether
our copy may read and free libcuml's handle.

### Verdict

It may, while three things hold: both copies are the same Treelite version (the
class layout), both are built with the same `__cxx11` string ABI (`Model` holds
`std::string`s), and one heap serves both (each frees what the other allocated).
Measured on the 3090 Ti, libcuml 26.12.00, Treelite 4.8.1, nvForest 26.12.00:

| Question | Evidence |
|---|---|
| Version | cuML's and nvForest's `get_treelite.cmake` both pin tag 4.8.1 (79c2fe2); the model libcuml returns is stamped 4.8.1 |
| Layout | the size and offset of every field of `Model`, `ModelPreset`, `Tree` and `ContiguousArray` agree under GCC 14 and 15, C++17 and C++20; `sizeof(Model)` is 320, and libcuml allocates 320 bytes for one |
| C++ ABI | libcuml, libnvforest and the wheel's libtreelite are all built by Red Hat GCC 14.2.1 with the `__cxx11` strings; our shims by GCC 15.3 with the same |
| Allocator | every library imports `malloc`, `free` and `operator new`/`delete`, and defines none, so there is one heap. `~Model` is virtual, so our `TreeliteFreeModel` runs libcuml's destructor |
| Exceptions | Treelite's C API returns −1 on junk or truncated bytes and leaves the handle null; libcuml's `raft::exception` and nvForest's `type_error` and `model_import_error` are caught in our code |
| Round trip | classification with 2 and 3 classes and regression, float32 and float64: serialize, free, reload, import, predict. The reloaded forest's bytes and predictions equal the original's bit for bit |
| Python cuML | Python 26.12 loading the same bytes gives the same predictions, per-tree outputs and leaf ids, bit for bit (24 models). An independent Python fit gives the same bytes, importances and SHAP values too, float64 regression aside (below) |
| Reverse | libcuml's `extract_path_info` and `gpu_treeshap` read a forest our Treelite reloaded |
| ASAN, UBSAN | clean, leak check included, against the wheel's library and against a Treelite built from source under the same sanitizers. Leaking one handle on purpose is reported, so the leak check sees across the libraries |

`shim/ensemble/tests/treelite_*_test.cpp` keep the round trip, the reverse
crossing, single-leaf forests and the refusals, plain and sanitized.

### Rules for E1 and later

- `TreeliteSerializeModelToBytes` and `TreeliteDumpAsJSON` return a buffer
  owned by the calling thread and overwritten by its next call: copy it
  before the job returns.
- **libcuml aborts the process when an exception leaves its tree builder.**
  `randomforest.cuh:518` grows the trees in an OpenMP region with no `catch`.
  Two ways in were hit: a handle without a stream pool, and running out of
  device memory (`rmm::out_of_memory`, exit 134). The handle libraftrkt
  gives has no pool, so a fit runs on a copy of it with one
  (`with_stream_pool` in the fixture). Out of memory cannot be caught from
  outside.
- **Two OpenMP runtimes are mapped, and that is harmless.** The Treelite
  wheel carries `libgomp-e985bcbb`, the RAPIDS wheels `libgomp-ab7583be`:
  different sonames, the same 439 versioned symbols. `LD_DEBUG=bindings` in
  one Racket process shows that loading the ensemble shim binds libtreelite's
  OpenMP calls to libcuml's copy, so the wheel's is mapped and idle. With
  libtreelite loaded alone first, each library keeps its own copy and both
  run. Either way 10 rounds of an ivfpq and an HDBSCAN fit, then a threaded
  Treelite prediction, match nvForest's predictions.
- **float64 regression is not reproducible,** even with `n_streams` 1: 60
  Python fits of one 600×8 problem gave 8 distinct tree structures and
  predictions up to 0.118 apart. Classification and float32 regression gave
  one model over 20 fits. A twin must compare one model's bytes, not two
  fits.

### Decisions

| id | question | taken | alternative |
|---|---|---|---|
| E0-a | Which libtreelite | The PyPI wheel's library, pinned by hash, with the headers of the same tag: libcuml's own toolset, and how every RAPIDS library here arrives. | Build it from source (passes the same probe). `HIDE_CXX_SYMBOLS` must stay off: nvForest needs `treelite::ConcatenateModelObjects`. |
| E0-b | nvForest's headers | Taken from the libnvforest wheel rkt-raft already pins, so library and headers cannot drift. They equal tag v26.12.00 (5502a58) but for two generated files. | Fetch the tag. |
| E0-c | libnvforest | Nothing to add: libcuml needs it, so it is in the RAPIDS set. | |

### Size and licences

libnvforest.so adds nothing, as the RAPIDS set carries it already
(22 323 280 bytes). Treelite adds 3 103 161 bytes: libtreelite.so
2 849 872 and the wheel's own OpenMP runtime, `libgomp-e985bcbb.so.1.0.0`,
253 289. The scaffold's `libcumlrkt_ensemble.so` is 5 818 440 bytes.
A native package could drop the 253 289 by pointing libtreelite at the
RAPIDS wheels' libgomp.

To carry: Treelite and nvForest (Apache-2.0); mdspan (Apache-2.0 with LLVM
exceptions), RapidJSON and nlohmann/json (both MIT), compiled into
libtreelite; and libgomp (GPL-3.0 with the GCC runtime exception).

## Decisions recorded in leg E1a (#197): the forest model, its bytes and release

`forest-model` is a `native-model` with its own struct type. This half loads,
checks, serializes and releases it; prediction is E1b.

### What nothing upstream checks

Treelite's reader and nvForest's importer trust every size and index in the
bytes, so `scan_forest` (`shim/ensemble/src/`) runs before both. Beyond the
approved list it refuses what nvForest reads past, misreads or multiplies:

| Refused | Because |
|---|---|
| a leaf vector whose length is not the forest's outputs, scalar and vector leaves in one forest | the leaf's index is multiplied by the outputs on the GPU |
| a tree whose target or class id is not its position modulo the outputs | nvForest adds tree i to output i mod n whatever the ids say |
| an average over scalar trees that do not divide evenly over the outputs | it divides by trees / outputs |
| the postprocessor `max_index` | nvForest writes one output per row and leaves the rest uninitialised |
| a NaN threshold | no comparison with it holds, so every value would go one way |
| a categorical split with no categories, when no split of the forest lists one | nvForest evaluates such a forest as numerical; beside a listed category it reads an empty list right |
| a binary classifier with more than 1 class | nvForest's average divides by all the trees. No importer of Treelite 4.8.1 writes one, and libcuml writes the multi-class task |
| categories above 2³¹−2, or needing over 1 GiB of bits | each split stores a bit per category up to its largest, so a small file could ask for any amount |
| nodes whose leaf vectors or category lists overlap | shared lists make the import quadratic |
| more than 2²⁹ features, or 2²⁸ in float64, or 2³²−1 nodes | the widths of nvForest's fields: it adds the bytes of a row of X and of its workspace in uint32. The node limit has no test: the smallest such file is over 200 GB |

### Decisions

| id | question | taken | alternative |
|---|---|---|---|
| E1a-a | What a job is given for host bytes | A ticket that is never issued twice, looked up in a registry. The C type is a pointer, as in the spec, but it is never an address. | The address itself: a freed address can be handed out again, and a late job would then read another caller's bytes. |
| E1a-b | Where Racket's bytes meet the shim | Short calls in atomic mode, 4 MiB at a time. | One copy: it would stop every Racket thread for the whole forest. |
| E1a-c | Trimming CUDA's default pool | On every release, on collection and after a failed load, down to what is in use. | A lower release threshold on that pool, which is the whole process's setting. |
| E1a-d | `max_index` | Refused. Labels belong to a classifier's result, not to a `forest-model`. | |
| E1a-e | A threshold of +inf under `<=` or `>` | Loaded, and the model marked: its predictions refuse an X that holds +inf (E1b-f). The approved list refused the forest; the owner has not ruled on this yet. | Refuse the forest, which refuses most random forests scikit-learn fits on X with missing values. |

### Probes

- **An infinite threshold.** At x = +inf nvForest on the GPU takes
  `x <= +inf` as false and `x > +inf` as true, since `x <= t` is read as
  `x < nextafter(t, inf)`; every other input, NaN included, agrees with
  Treelite's own prediction (`forest_agreement_test.cpp`). scikit-learn writes
  `<= +inf` to split missing values from the rest: with NaN in X, nearly every
  tree of its random forests has one. So a load accepts these splits, against
  the approved list, and `forest::refuses_infinity()` marks the model, whose
  predictions refuse +inf in X. They refuse an X of the other dtype before that,
  so no value becomes +inf after the check.
- **Without the scanner.** The same hostile bytes given straight to Treelite's
  reader and nvForest's importer, each in its own process, segfault or run past
  3 s; `plans/upstream-bugs.md` has the counts. With it, all are refused or
  usable, also under ASAN and UBSAN (`forest_scan_test.cpp`).
- **A full pool.** A 256 MiB forest loads while raft's pool caches so much that
  less than that is free: CUDA takes the cached memory back from the other pool,
  so the load needs no trim and no retry. With the memory allocated rather than
  cached, the load fails with the kind `'out-of-memory`, and the next one
  succeeds. `forest-model-exhausted-test.rkt` has both laws; they fill the GPU, so
  they run only under `CUML_TEST_EXHAUST_GPU=1`.

## Decisions recorded in leg E1b (#197): prediction from a forest model

One C entry, `cuml_ensemble_forest_predict`, answers the value, the value of
each tree or the leaf of each tree. `predictor<T>` (`forest_predict.hpp`) cuts
X into batches and asks nvForest; its row limit is an argument, so that a gtest
can lower it.

| id | question | taken | alternative |
|---|---|---|---|
| E1b-a | Outputs that do not fit a block's shared memory, about 800 float32 classes or 25,000 trees | Answered, by summing the leaves in the shim (`forest_leaves.cu`): nvForest returns garbage there and Python does too (`plans/upstream-bugs.md`). Its leaf ids are right a row at a time. | Refuse such a forest, though libcuml can fit one. |
| E1b-b | Transforms on that path | nvForest's own `postprocessor`, with the parameters its importer reads. | A second copy of ten transforms. |
| E1b-c | The limit's size | The device's own `MaxSharedMemoryPerBlockOptin`, asked at each call. So a forest near the limit can be summed by nvForest on one GPU and by the shim on another. The shim adds the trees in order and nvForest in groups, so where a sum rounds, its last bits can differ between the two. | The 3090 Ti's number. |
| E1b-d | Batches | The largest that keep rows × columns, and rows + 3 times outputs × 256 threads, below 2³². A row is always a batch. | nvForest checks the second itself, for a smaller product, and raises. |
| E1b-e | A tree over 2²⁴ nodes in a float32 forest | Leaf ids refused, as nvForest writes them as floats. The value and the per-tree values are refused too where they do not fit shared memory, as the shim then finds the leaves by their ids; else they are answered. No such forest is built in a test: the refusal's function is tested alone. | |
| E1b-g | The leaves that the shim sums | One table on the device for each model, uploaded by the first prediction that needs it and freed by the release. Threads that need it at once wait for one upload, and a failed one is tried again by the next prediction. The collector's size for a model is fixed when it is built, so a forest whose outputs do not fit counts the table from its load. | Upload it at every call: 800 MB for 100 trees of 2,000 leaves and 1,000 float32 classes. Or grow the collector's size after the first prediction, which every family's models would have to report. |
| E1b-f | +inf in X | Refused by a forest that splits at +inf under `<=` or `>`, wherever in X it is, and taken by every other. The owner has not ruled on this yet; the check is a commit of its own. | Answer as nvForest does, wrongly; or look only at the columns that are split there. |

## Decisions recorded in leg E2 (#198): the random forest classifier

The first PR is the fit in C++, `cuml_ensemble_random_forest_classifier_fit`.
libcuml grows the trees in an OpenMP region that catches nothing
(`randomforest.cuh:518`), so an exception there ends the process. Everything
that can fail is therefore settled before it:

| Step | File in `shim/ensemble/src/` |
|---|---|
| options, and what cuML makes of them | `forest_options.cpp` |
| shapes, codes, X, weights, sizes; the result is a `training` | `forest_fit_checks.cpp`, `forest_weights.cu` |
| the blocks that the fit will allocate, and the message when they do not fit | `forest_fit_footprint.hpp` |
| allocating them all at once, then freeing them | `forest_fit_trial.hpp` |
| the least that the host will hold, against its memory | `forest_fit_host.hpp` |
| the stream pool, the trial and the fit | `forest_fit.hpp` (`grow`) |
| the device's lock, from the first check until the forest is published; giving the pool's memory back | `forest_fit.hpp` (`fit_alone`), `fit_turn.hpp` |

What still ends the process: device or pinned memory that another thread or
process takes between the trial and the end of the fit, a host `bad_alloc` or
the OOM killer where the forest is larger than its least, and a CUDA launch or
driver error.

| id | question | taken | alternative |
|---|---|---|---|
| E2-a | `max-features` as a count | Exactly that many columns: `max_features_ratio` finds the ratio. The owner has not ruled on this yet; Python's count is that function without its loop. | Python's m / d, which samples one column fewer for 4,608 of the 131,328 pairs up to 512 columns. |
| E2-b | `max-samples` below 1 without bootstrap | Refused, in `require_max_samples` alone. The owner has not ruled on this yet. | Ignore it with a logged warning, as cuML does. |
| E2-c | A fit that does not fit | Refused, naming what to lower. The batch is already lowered to the rows over `min-samples-split`, which changes no forest. The owner has not ruled on more. | Halve the batch until it fits. |
| E2-d | Weights without bootstrap | Their sum, the least of them and the quotient of the two must be normal in X's dtype. Past that the gains are 0 or NaN and the trees have no splits, silently. | |
| E2-e | Class weights that are all 1 | No weights, as in Python. Weights of 1 grow the same forest, byte for byte (100 pairs, 256 to 1,000,003 rows, both dtypes, with bootstrap and without), and take more memory. | |
| E2-f | Another device than 0 | One stream. OpenMP's threads start on device 0 and cuML does not move them. Read, not measured: there is one GPU here. | |
| E2-g | A CUDA error that another call left on the thread | Nothing to do. Every library here links a CUDA runtime of its own, so libcuml sees only its own errors: a fit after a failed `cudaSetDevice` of ours works [measured]. One that libcuml left raises in the quantile step, before the region [read]. | |
| E2-h | Two fits at once on a device | The second waits in its job before its checks, so a bad option of its own is refused only after the first fit. Its checks allocate (8 bytes a row for weights), and could take what the first one's trial found. | |
| E2-i | The largest weights | Their sum is at most half of float64's maximum: cuML adds them in another order. | |
| E2-j | `max-samples` of nearly 2³¹ rows | At most 2³¹ − 128 are drawn: the next float32 is past cuML's int. | |
| E2-k | More trees than the host holds | Refused before the data are read, when the least that the trees need is more than the machine's memory: cuML's record, Treelite's tree, and one node with its values for each. Linux would grant it and then kill the process. | |

### Probes

- **The formula.** 29 fits, 1 to 10⁶ rows and 1 to 2,000 columns, at most
  807 MiB each. While the trees grow, libcuml held at most 99.8% of the
  estimate. Finding the quantiles needs three copies of min(n, 4 × bins) rows of
  X, up to 12.7 times the rest for 2,000 columns and few nodes, so the list has
  a block for what they need beyond it.
- **Thrust's scratch.** Two of its calls count. The row sampler's `copy_if`
  goes over every row that the fit holds, those of weight 0 included: 0.013
  bytes a row, 126 KB at 10⁷ rows. The partition's `inclusive_scan_by_key` goes
  over the rows and up to 128 slots more for each node of the batch: 0.08 bytes
  a slot, so 161 KB in batches of 1,000 nodes and 1.4 MB in batches of 200,000,
  both at 2 × 10⁶ rows. The estimate allows 0.25 for each row and slot, and
  64 KiB.
- **What the pool keeps.** A refusal of 879 MiB left 576 MiB in raft's pool, and
  a fit 904 MiB. `fit_alone` trims it after a refusal, and after the trees are
  grown, before nvForest loads them; both times once the weights are freed. It
  never trims between a trial that succeeds and its fit. For 785 MiB it takes 45 ms, and the next fit 20 ms more;
  a fit of 16 MiB pays nothing measurable.
- **A full pool.** In a CUDA pool with a hard limit just above the estimate, 240
  of 240 fits ran. In one of 512 MiB cut up by random live blocks, 1,094 random
  fits ran and 106 were refused; none ended the process.
- **The trial's time.** 2 to 6 ms at 2,000 rows, 34 ms at 10⁷ rows with 16
  streams, where one tree for each stream took 950 ms. Most of it is the pinned
  blocks. It is never skipped.
- **Weights.** In float32, equal weights still split from 2⁻¹²⁷ up to a sum of
  2¹²⁷; one step below, the trees change, and further down they are stumps.
  Beside a sum of 2⁶⁴, weights of 2⁻⁸⁷ or less gave stumps for gini, and other
  trees and then stumps for entropy.
- **Threads.** cuML asks `omp_get_max_threads()`: 16 here from any thread, 1
  under `OMP_NUM_THREADS=1`. `ML::set_rf_params` applies it, so the trial reads
  the streams from its result.
- **The forests.** E1's `forest` takes stumps, 1,000 classes and float64 with no
  change.

### The classifier in Racket

The second PR binds the fit and answers for it. `forest_classify` is one job for
the labels, the probabilities and their logarithms: labels come from the
probabilities on the device, so a tie has one rule.

| id | question | taken |
|---|---|---|
| E2-l | `'sqrt` and `'log2` | √d / d and log₂(d) / d in float64, as Python has them. `'log2` of one column is 0 and is refused. |
| E2-m | A NaN or an infinity at prediction | Refused. No row of the fit had one, so no split has a side for it. `forest-model-predict` still takes both. |
| E2-n | Which settings the regressor will share | All but the criterion and the class weights: `forest-arguments/who` in `random-forest.rkt`. |
| E2-o | A class without weight under `'balanced` | The fit's job answers its code and fits nothing, as `svc_fit` does, and Racket refuses the label. |
| E2-p | Predicting the training labels | Holds without bootstrap and limits when a column tells every row from the others and `n-bins` is at least the number of rows: 200 such rows miss some at 128 bins and none at 1,024. Distinct rows are not enough: the four corners of a square with equal classes across give every split a gain of 0. |
| E2-q | Helpers that a third family needs | Moved to `cuml-core-lib`: `drawn-seed` (from manifold's `support.rkt`), `flag/who` (from `glm.rkt`), `class-weight-value/who` and the refusal of a single class (from the SVC). |
| E2-r | The memory of a prediction | Labels are taken from 2²² shares at a time, so they need no more for more rows; the probabilities need theirs. A prediction that runs out, `forest_predict`'s too, trims raft's pool as a fit does (`trimmed_when_full.hpp`), but not while a fit has the device: the fit counts on that memory. Its trim is then due, and made when the fit's turn ends (`fit_turn.hpp`). |
| E2-s | How far entropy may miss the best split | Derived, in the laws: a chosen split's gain is within (16 log₂ k + 3k + 5) ε of the best, to first order in u = ε/2. In `EntropyGain` a term's roundings are the log (2u), log 2 (2u), the division, both products and 1/n: 8u of the term. The children's terms add up to at most log₂ k, and so does the parent's: 16u log₂ k. A log's argument is off by 2u, so its term by 2u / ln 2 of its share of the rows, for children and parent: 4u / ln 2. The other 3k − 1 additions round sums that stay in [−1, 1]: after each class the sum is that class's part of the information, which is not negative and at most 1 bit in all, and a class's two child terms take at most 0.54 from it. One gain is off by at most (16 log₂ k + 3k + 4.78) u, and two are compared. Assumed: a log within 1 ulp, IEEE division, no weights and counts below 2²⁴. |

### The estimator and the twins

The third PR wraps the classifier as an estimator and holds it to Python. For
the same options and seed the forest's bytes, the importances, the
probabilities, their logarithms, the labels and the score are Python cuML's, bit
for bit: every option away from its default, weights with bootstrap and dyadic
ones without, 1 and 4 streams, 2, 3 and 10 classes, both dtypes, and breast
cancer, iris and wine.

| id | question | taken |
|---|---|---|
| E2-t | An integer `max-features` against Python | It crosses as (m + 1/2) / d, and as 1 for m = d, since E2-a gives exactly m columns. Python's 13 of 22 columns are our 12; its 13.5 / 22 are our 13. |
| E2-u | Releasing an estimator's forest | `with-native-models` on the forest of its model, as for any native model; no release of its own. `fitted?` stays true, the predictions and `score` are refused, and a new fit has a forest of its own. |
| E2-v | scikit-learn | Two laws that no seed breaks: without bootstrap both predict the training labels, with root gains within the rounding of ours; and both label a point inside a blob's bounding box as the blob when every axis separates the two. No bound on accuracy holds for every seed. |

## Decisions recorded in leg E3 (#199): the random forest regressor

The first PR is the fit in C++, `cuml_ensemble_random_forest_regressor_fit`, and
`cuml_ensemble_forest_regress`, a vector for a forest of one output. The fit is
E2's: the same lock, trial, stream pool and checks, over a `training<T, T>`. A
regression adds 8 bytes to each bin for its sum of targets, 16 in all, and 24
for weights without bootstrap.

**Can a target reach the region and silently spoil the forest?** Without checks,
yes: a gain that overflows, vanishes or drowns in rounding leaves its node
whole, and cuML says nothing. `checked_centre` (`forest_target_checks.cpp`, over
the reductions in `forest_targets.cu`) refuses those targets, or has mse fit
them less their median. It reads the rows of positive weight only. With u half
of X's dtype's epsilon, ȳ the weighted mean, Y the largest |y|, W the weight of
a tree's rows (their number with bootstrap or without weights), w the least
weight, c the lower median by weight, h and r the distances from c that half and
nine tenths of the weight are within, over 0.6745 and 1.645 (the standard
deviation of a normal sample), s the smaller of h and the standard deviation, and
D what all of a tree's splits can gain (the variance, or the criterion's deviance
from ȳ). Where that part is within e·|c| of c, its distance is that of the others.
e is 8u in float32 and 1,024u in float64: n rounded parts of a value, added up
again, miss it by at most (2n − 1)u and say nothing of one another, and beyond
four parts float32's targets may truly differ by so little.

| Rule | For | Without it |
|---|---|---|
| y ≥ 0 | poisson | NaN gains (E3-1) |
| y > 0 | gamma, inverse Gaussian | the same |
| trees · Y ≤ max/4 | all | the sum over the trees overflows and the forest predicts NaN |
| s ≥ max(12.5, trees/5) · u · \|c\| for 2 trees and more | all but equal targets | the sum over the trees rounds the forest's answer away |
| W·Y²·max(1, W) ≤ max/4 | mse | S² overflows |
| D ≥ 2¹¹u · (ȳ·max(1, \|ln ȳ\|) for poisson, max(1, \|ln ȳ\|) for gamma, 1/(2ȳ) for inverse Gaussian) | the other three | the gains are noise (E3-3) |
| the same about c, for the deviance of targets r from it | the other three, unless c is 0 | a few far targets make up D, and the gains of the rest are noise |
| min(1, W)²·D normal | mse | S² vanishes |
| 4u²·(D + ȳ²)·W/w ≤ D | mse, weights without bootstrap | a side's sum is the node's less the other's, both rounded; its square over a small weight beats every real gain |
| the positive targets add more than 10ε/m each on average, and all but the largest more than 10ε together | the other three | cuML splits off no side whose targets add up to 10ε or less |
| the targets that add 5ε/m or less each hold at most a hundredth of D | gamma, inverse Gaussian | the same, for the smallest, which may hold most of the deviance |
| W·Y·(max \|ln y\| + ln(W/w)), W·max \|ln y\|, or W² and W/min y, at most max/4; W·Y too | poisson, gamma, inverse Gaussian | a term overflows |
| w² normal; min(1, W)·D normal | inverse Gaussian; the other three | a term vanishes |

| id | question | taken | alternative |
|---|---|---|---|
| E3-1 | Targets outside a criterion's domain | Refused, in `require_domain` alone. The owner has not ruled on this yet. | Fit them, as cuML does. |
| E3-3 | Targets that vary too little about their mean | mse: where the variance is below 2¹⁶ roundings of ȳ² (`least_uncentred`), or h² below as many of c² (with only what is equal to c left out of h), the fit grows from a copy of the targets less c, and c is added back to every leaf, so predictions, each tree's values and the bytes are in y's units. Elsewhere the forest is Python's bit for bit. No shift leaves the other three the same: refused below 2¹¹ (`least_accepted`), with the advice that works, `'mse` or float64. Equal targets pass, less themselves for every criterion. The measurements are under Probes. The owner has not ruled on this yet. | Refuse mse too, which would refuse 293 ± 0.5 K; or fit them as cuML does, which ruins forests. |
| E3-4 | A criterion of the other task | Refused by the shim's options: it ends the process in cuML's region. | |

Here m is the rows that a side may be asked to have: the larger of
`min-samples-leaf` and a ten-thousandth of the rows, at least 1. One row's weight
may be far below 10ε where there are many, as when the weights add up to 1.
Both rules for sides use the same m, so neither refuses what the other lets
pass for want of rows. They name the weights where equal ones would do.

**The centre.** The model is Treelite's, one tree beside the next, so the centre
goes back through `Tree::SetLeaf`: a prediction is the average of the trees, and
each moves by the centre. It is a target and not a mean, so whole targets stay
whole and their sums exact in any order, and a few far targets do not move it.
`lower_quantile` bisects the values' bits, 32 or 64 reductions, so it takes no
memory; all the checks together take 15 ms of a fit's 8 s for 10⁷ float32 rows,
and 49 ms of 10 s for float64. Equal targets are fitted as 0s, whose splits gain
nothing: every importance is 0, every tree says c, and the forest what the sum of
its trees rounds to, as in Python. An impurity is a variance, so `min-impurity-decrease`
means the same. In mse's own rules Y, ȳ and D are then the centred targets'. The
copy is made between the trial, which counts it (`forest_size::copied_targets`),
and the region, and rows of weight 0 are 0 in it. No difference overflows: the
largest target is at most a quarter of the dtype's.

### In Racket

The second PR is `random-forest-regressor-fit`, `-predict`, `-params`, `-result`
and the estimator, in the classifier's order of keywords and checks.

| id | question | taken | alternative |
|---|---|---|---|
| E3-5 | Who checks y | `y-targets/who` in core's `labels.rkt`, which was svr's: a device-vector of X's dtype. svr, mbsgd's regressor and the forest share it. The shim checks its length and values. | A copy in each family. |
| E3-6 | The result before out-of-bag results exist | All four fields from the start, the last two `#f` until fits computed them. The constructor checks them: a flonum with a float64 device-vector, or `#f` twice. | Two fields now and two later, which would break every match on the result. |
| E3-7 | The exact `1` as `max-features` | One column, as for the classifier; the default `1.0`, a fraction, is all of them. | |
| E3-8 | What the twins claim | Bit for bit for targets that are not centred and whose sums are exact: 64ths, and diabetes' whole numbers. They hold just outside both rules for a centre, and a forest just inside either differs. Where `'mse` centres, the tests compare the forest with that of the targets less their median, and its R² with float64's. | Python's forests everywhere, which the centre changes on purpose. |

For a caller, 2¹⁶ roundings are a standard deviation of 6.25% of the mean in
float32 and 2.7e-6 of it in float64, or half of the targets that differ from the
median within 4.2% and 1.8e-6 of it. 2¹¹ of them are 1.1% in float32 for inverse Gaussian, and
1.6% times √max(1, |ln ȳ|) for poisson and gamma: above a mean of about 9e6 that
is more than mse's 6.25%. The manual gives only the first two, rounded.

The laws hold a split's gain against every other split of its node, in exact
rationals or 160-bit logarithms, to within what cuML's kernels may round: with u
the unit roundoff of X's dtype, A a node's weighted mean of |y|, Y its largest,
Λ its largest |ln mean|, q its least mean, K = ½Σ(w_c/w)/ȳ_c, and δ the relative
error of a sum (0 where the sums are exact), (22u + 8δ)YA for mse, (18u + 4δ)A(1 + Λ)
for poisson, 18u(1 + Λ) + 4δA/q for gamma and 16uK + 4δA/q² for inverse Gaussian.

### Out of bag

The third PR scores both forests by the rows that their trees did not draw.
libcuml marks each tree's draws in a bool for each row, tree after tree, when
`fit_treelite` is given the memory. `run_region` allocates it with the rest of
the fit and `grow` hands it on. `out_of_bag` (`forest_oob.hpp`) then has nvForest
answer X tree by tree, and averages for each row the trees that did not draw it.
It runs before anything is published, in `then_trimmed`, still under the
device's lock: a fit whose trees drew every row leaves its deposits open.

| id | question | taken | alternative |
|---|---|---|---|
| E3-2 | A row that every tree drew | NaN, and it does not count in the score. | Python's 0.0, a warning, and also no count. |
| E3-9 | The score | cuML's Python has accuracy for the classifier, the first of equal shares being the class, and `r2-score` for the regressor. Neither takes the sample weights. The means are added in float64 in the trees' order, so they are Python's bit for bit where the forest is. So is the accuracy. R² is `r2-score`'s own over the counted rows, bit for bit; Python's differs in rounding, and adds float32 targets in float32. | |
| E3-10 | R² in the ensemble's library | `r2_of` moved from the metrics family to `shim/common` (`r2.hpp`, `r2.cuh`), and each library compiles its own. The rows without an answer are taken out first, so that the sums round as `r2-score`'s of the others. | A second R², or weights of 0, which add in another order. |
| E3-11 | Memory | The trial counts the marks, a byte for each row and tree, and all that `out_of_bag` allocates: the means, a batch's answers by tree, the counted targets, and, where a row's answers are too many for nvForest, the numbers of a batch's leaves twice. The message names the marks, and `#:n-estimators` and `#:oob-score` where they would help. | The marks alone, which leaves a grown forest to fail for want of memory. |
| E3-12 | What the trial leaves out | The forest that nvForest holds, whose size is known only once it has grown; and the table of its leaves, for a row's answers too many for nvForest (`predictor`): more than 25,344 in float32 or 12,672 in float64 on this GPU, say 260 or 130 trees of 100 classes. A fit that runs out there raises `'out-of-memory` and works again later. | |
| E3-13 | Batches | At most 2²² answers of single trees at once, and for a column-major X as many of its values, which are copied by row. A batch's size changes no bit. | |
| E3-14 | `'mse` with a centre | The answers come from the finished forest, with the median back in its leaves, and are held against the caller's targets. | |

### Probes

256 rows of 1 to 64 in one tree without limits or bootstrap, which has an R² of
1. Each cell is the powers of two by which the targets, or weights of 1, may be
scaled: what the rules take, and in brackets what keeps an R² of 0.95.

| | float32 y | float32 weights | float64 y | float64 weights |
|---|---|---|---|---|
| mse | −67 to 48 (−76 to 51) | −75 to 48 (−79 to 51) | −515 to 496 (−537 to 499) | −523 to 496 (−542 to 499) |
| poisson | −24 to 105 (−23 to 108) | −24 to 108 (−23 to 113) | −53 to 998 (−52 to 1001) | −53 to 1004 |
| gamma | −20 to 111 (−24 to 115) | −20 to 111 (−24 to 115) | −49 to 1007 (−53 to 1011) | −49 to 1007 |
| inverse Gaussian | −20 to 111 (−24 to 120) | −20 to 54 (−24 to 55) | −49 to 1007 (−53 to 1016) | −49 to 502 (−53 to 503) |

The least R² inside is 0.948, for poisson at the lower end.

- **How much of the mean the targets may be (E3-3).** 20,000 rows of 20 uniform
  columns, ten of which add up to a signal of variance 1, under noise of variance
  9; 100 trees with bootstrap, of depth 8 and without limit; three seeds. The
  most held-out R² that today's path loses against float64 on the same targets
  less their mean, by the spread in roundings, in float32 at depth 8:

  | | 2⁶ | 2⁷ | 2⁸ | 2⁹ | 2¹⁰ | 2¹¹ | 2¹² and more |
  |---|---|---|---|---|---|---|---|
  | mse | 0.535 | 0.348 | 0.053 | 0.020 | 0.008 | 0.003 | 0.002 |
  | poisson | 0.749 | 0.476 | 0.056 | 0.027 | 0.008 | 0.001 | 0.001 |
  | gamma | 0.505 | 0.176 | 0.065 | 0.025 | 0.008 | 0.001 | 0.002 |
  | inverse Gaussian | 0.735 | 0.614 | 0.082 | 0.024 | 0.010 | 0.002 | 0.002 |

  In float64 at depth 8 the losses at 2⁹, 2¹⁰ and 2¹¹ are 0.015, 0.007 and 0.001
  for mse, 0.019, 0.005 and 0.002 for poisson, 0.022, 0.009 and 0.003 for gamma,
  and 0.020, 0.011 and 0.007 for inverse Gaussian. Trees without limit lose less
  at 2⁹ and below, and scatter by up to 0.009 above it.

  So the least spread that loses at most 0.01 is 2¹⁰, and 2¹¹ for inverse Gaussian
  in float64. The refusals are at 2¹¹. Mse's centre, which costs nothing but
  Python's exact bits, has a margin of 64. These are losses for a signal of a tenth
  of the spread. A weaker one drowns first: for one of a thousandth among 600,000
  rows of 10 columns, just above 2¹¹, poisson has 0.019 of the held-out signal in
  float32 and 0.548 in float64. As a standard deviation over the mean:

  | | float32 | float64 |
  |---|---|---|
  | mse is centred below | 0.0625 | 2.7·10⁻⁶ |
  | inverse Gaussian is refused below | 0.011 | 4.8·10⁻⁷ |
  | poisson and gamma are refused below, times √max(1, \|ln ȳ\|) | 0.016 | 6.7·10⁻⁷ |

  A single column without noise, which the first measurements had, hides this: it
  kept an R² of 0.98 at 2⁶.
- **A few far targets.** The columns above, the targets M ± 3.2 with a share set
  to 0 and marked by a column; 50 trees of depth 9. Held-out R² of the other rows:

  | M | zeros | cuML in float32 | less the mean | less the median | float64 |
  |---|---|---|---|---|---|
  | 1000 | 0 | 0.615 | 0.791 | 0.791 | 0.791 |
  | 1000 | 1% | 0.578 | 0.787 | 0.787 | 0.787 |
  | 1000 | 30% | 0.630 | 0.766 | 0.770 | 0.770 |
  | 1000 | 55% | 0.622 | 0.710 | 0.622 | 0.720 |
  | 5000 | 0 | 0.062 | 0.791 | 0.791 | 0.791 |
  | 5000 | 0.5% | 0.048 | 0.784 | 0.785 | 0.785 |
  | 5000 | 1% | 0.044 | 0.786 | 0.787 | 0.787 |
  | 5000 | 5% | 0.047 | 0.785 | 0.786 | 0.786 |
  | 5000 | 30% | 0.045 | 0.321 | 0.770 | 0.770 |
  | 5000 | 45% | 0.059 | 0.146 | 0.756 | 0.756 |
  | 5000 | 55% | 0.041 | 0.132 | 0.041 | 0.720 |

  A second seed and a second generator say the same. **Where more than half of the
  targets are far from the rest, the median is among them and the rest stay as
  cuML has them**: at 5000 and 55%, 0.041 against float64's 0.720. The spread's
  own median holds to a half too; the quartiles would stop at a quarter.
  So of targets 0 ± 1 and 10⁴ ± 1, half each and in one column, float32 explains
  0.956 of the upper group's own variance and float64 0.998.
  Unmarked zeros spoil the rows beside them in either dtype: with one to 50 among
  10⁵ of 10⁴ ± 1, float32 is within 0.001 of float64's R² over the others, for
  eight seeds, whatever that is.
  Nothing centres the other three criteria, so there such targets are refused, but
  by the distance of nine tenths and not of half: of ordinary targets most may lie
  close together and the rest decide the fit. Held-out R² of the other rows at
  5000, the far ones 1 (they are 0 above), unchecked in float32:

  | far | poisson | gamma | inverse Gaussian | float64 | |
  |---|---|---|---|---|---|
  | 0.5% | 0.006 | 0.001 | 0.013 | 0.785 | refused |
  | 1% | 0.012 | 0.004 | 0.007 | 0.787 | refused |
  | 5% | 0.008 | 0.003 | 0.008 | 0.786 | refused |
  | 9% | 0.004 | 0.000 | 0.005 | 0.779 | refused |
  | 11% | 0.007 | 0.002 | 0.003 | 0.780 | taken |
  | 30% | 0.001 | 0.010 | 0.003 | 0.770 | taken |
  | 45% | 0.004 | −0.004 | 0.003 | 0.755 | taken |

  **So where a tenth of the targets or more are far from the rest, these three fit
  the rest as cuML does, which may be not at all: use `'mse` up to a half, and
  float64 beyond.** At 1000 inverse Gaussian keeps 0.34 to 0.69 of them, and
  poisson and gamma at most 0.06.
  What the median distance refused and nine tenths take, 20,000 rows of three
  columns, 50 trees, in deviance explained:

  | | criterion | cuML in float32 | float64 |
  |---|---|---|---|
  | prices, 40% 9.99, 30% 10.00, the rest lognormal | gamma | 0.9534 | 0.9534 |
  | request times, 60% ended at 30 s + 2 ms | gamma | 0.9702 | 0.9702 |
  | wages, 30% 15.00, 25% 15.25, the rest above | gamma | 0.8960 | 0.8959 |
  | packs of 1 kg ± 5 g, 60%, and bulk | gamma | 0.9829 | 0.9829 |
  | seats, 45% 180, 15% 178 or 179, the rest fewer | poisson | 0.9959 | 0.9959 |
  | 97% 10⁴, 2% 10⁴ + 1, 1% 10⁶ | gamma | 0.9717 | 0.9717 |

  The scale is a normal sample's. Of targets at two ends with next to nothing
  between them, the rule asks for up to 2.7 times the deviance that 2¹¹ does.
- **A sum over many trees.** nvForest adds up every eighth tree in X's dtype, then
  the eight sums, so what it rounds away grows with the trees. 2,000 rows of one
  column without noise, trees of depth 8, up to 24 values of c between 1 and 2.
  The most R² that float32 loses against float64, by the spread in roundings of c:

  | trees | trees/6 | trees/5 | 12.5 |
  |---|---|---|---|
  | 3 | | | 0.004 |
  | 10 | | | 0.006 |
  | 64 | 0.014 | 0.009 | 0.010 |
  | 100 | 0.014 | 0.009 | 0.024 |
  | 300 | 0.011 | 0.008 | 0.23 |
  | 1,000 | 0.010 | 0.007 | 2.4 |

  With 200 columns the losses at the rule's bound are the same. A thousand trees
  need Unix times to vary by 21,000 s, and 293 K by 0.0035 K. The rule goes by the
  worst c: at 1.77·10⁹ ± 2,000 s and 100 trees, which it refuses, the loss is
  0.0095, and at 1,000 trees 0.69.
  It goes by the nearer half, not by nine tenths, for nothing here centres a loss
  away: of ±2,000 s with 11% of 0s, 1,000 trees would keep 0.27 of the others
  against 0.999 and say nothing. Near a half it comes late: with 45% of 0s, 300
  trees are taken and keep 0.922.
  What is within e of c counts as c, or targets that add up to 1 but for a
  rounding, 70% of them among others from 0 to 1, would be refused, though 100
  trees explain 0.670 and one 0.668, in either dtype; of a million sums of seven
  such parts none is off by more than 5u. Of sums of 200, 95% of the targets, a
  tail is beyond 8u: float32 refuses them at 100 trees, and float64 has 0.750.
  **So where a hundredth of the targets are far, a cluster no wider than e is one
  value**: Unix times ±300 s with 1% of 0s are taken in float32, whose steps there
  are 128 s, and 100 trees keep 0.523 of the others against 0.996. Without the 0s
  they are refused.
- **The smallest sides.** 2,000 targets from 10⁻⁹ to 10⁻³, one tree, float32: at
  10⁻⁹ inverse Gaussian explains 0.720 of the deviance, and 0.998 of the same
  targets times 1,000. A tree without noise loses nothing until the least target
  is a sixteenth of 10ε, so the rule refuses up to 8 times too early, and
  rescaling always helps.
- **Many rows of little weight.** Eight trees of poisson and gamma targets of mean
  1, their weights such that a side needs 1 to 1,024 rows. Of 2·10⁶ rows at
  min-samples-leaf 1, up to 256 rows a side did better on held-out rows than
  equal weights; at 100, up to 64 lost at most 0.001 of the deviance and 256 lost
  0.010 for gamma. So a side may be asked for a ten-thousandth of the rows.
- **The least weight.** In float32, with a mean of 10, weights of 2⁻⁴⁴ beside 1
  turned importances of 0.77, 0.19 and 0.04 into 0.30, 0.68 and 0.02. The bound
  of the table was 6,400 there and 410 in the worst fit that kept its
  importances, so the rule refuses up to 400 times too early.
- **Memory.** With bins of 16 and 24 bytes the peak stays within the estimate
  over E2's grid. In 15 fits more, of 1 to 10⁶ rows, it was at most 99.7% of it.
- **The forests.** E1's `forest` takes stumps, one column, and float64 trees of
  600,000 rows (267 MB) with no change.
- **What `#:oob-score` costs.** 10⁶ rows of 10 float32 columns, 100 trees of depth
  8, seven pairs of fits on a loaded machine, least and median ms:

  | | row-major | with | column-major | with |
  |---|---|---|---|---|
  | regressor | 2226, 2414 | 2431, 2657 | 2018, 2371 | 1969, 2532 |
  | classifier | 1501, 1689 | 1487, 1838 | 1106, 2165 | 1332, 1704 |

  It adds at most a quarter of a second. The copies by row of a column-major X do
  not show, so the batches stay as they are.
- **The estimate with marks.** 24 sorts of fit (both dtypes, layouts and tasks, 2
  and 50 classes, 200 and 20,000 rows), each with 2 and 40 trees and batches of 1
  and 64 nodes, in one stream and in two: the region's peak, marks included, was
  at most 97.9% of the estimate. The whole call's was exactly the estimate, which
  its trial allocates, so `out_of_bag` stayed below. In a weighted fit the checked
  weights are on the device before the trial, 8 bytes a row beside the estimate.
- **A crash of memcheck.** Of two streams or more, a fit under compute-sanitizer
  13.2 may end in a segmentation fault (exit 11) after "0 errors": 4 times in 37
  runs of one test with the marks, once in 45 without them, and once in 355 runs
  of `ForestFitMemory`, which has no marks. The two dumps have the same fault, a
  copy in libcuda, once under the tool's own frames on a thread that grew trees.
  With one stream it never came in 40 runs. Another loop, of 12 runs each: none
  in two streams with the marks, 3 in two streams without them, and none in one
  stream with them. So the marks are not shown to be the cause; two streams are
  what every crash had. The same fits do not crash without the tool, nor under
  ASAN and UBSAN. The out-of-bag tests grow in one stream, but for those named
  `TwoStreams`, which `scripts/gpu-suite.sh` keeps from memcheck. The older tests
  of two streams still run there (#226).
