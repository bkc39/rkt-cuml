# AGENTS.md

Canonical agent guidance for rkt-cuml. Keep it current in the same change as
the code.

## Project overview

Racket bindings to NVIDIA cuML (RAPIDS 26.12), built on
[rkt-raft](https://github.com/bkc39/rkt-raft): cuML runs on raft's device
arrays, resources and jobs, and its errors are raft's. cuML is GPU-only.
Scope: clustering (k-means, DBSCAN, single-linkage agglomerative,
spectral, HDBSCAN) and metrics (contingency, adjusted Rand, silhouette,
trustworthiness, R², accuracy, mean squared error), preprocessing (standard
scaling), decomposition (PCA) and manifold (UMAP, t-SNE, spectral embedding); epic #53 adds the rest of decomposition and
manifold, and epic #97 linear models (ordinary least squares, `linear-regression`; ridge, `ridge`; lasso and elastic net, `lasso` and `elastic-net`; logistic regression, `logistic-regression`; minibatch SGD, `mbsgd-regressor` and `mbsgd-classifier`), and epic #167 support vector machines (binary `svc` in leg V0, #168; epsilon-SVR `svr` in leg V1, #169; `'precomputed` kernels in leg V2, #170; multiclass `svc` and class weights in leg V3, #171), and epic #117 nearest neighbours (exact brute-force `nearest-neighbors` in leg N0, #118; the graph and the ivfflat, ivfpq and rbc indexes in leg N1, #119; and the radius graph in leg N2, #120). `plans/layout.md` holds the owner's decisions;
`plans/starting-notes.md` what rkt-raft established.

## Layout

A multi-package repository in typed-racket's style: every package is
`(define collection 'multi)` and adds modules to the one `cuml/` collection.

| Path | Package | Holds |
|---|---|---|
| `cuml-core-lib/` | cuml-core-lib | `cuml/core` (`exn:fail:cuml`), `cuml/estimator` (the estimator generics, `gen:neighbors` and `kneighbors` among them, loading nothing native), `cuml/core/private/` (the shared loader and staging; `logic-error.rkt`, the one `'logic` raise; `define-hyperparameters`, `define-codes`, `bound-params` and `boolean->int` (a boolean as 1 or 0, for every native flag argument) in `hyperparameters.rkt`, `define/who` in `define-who.rkt`, `deposit-for/who` in `deposit.rkt`; `model.rkt`, the native models: `native-model`, `deposit->native-model`, `live-anchor`, `native-model-release!`, `with-native-models`; `release.rkt`, `call-with-release` and `with-release`, restated from raft) |
| `cuml-cluster-lib/` | cuml-cluster-lib | `cuml/cluster` (k-means: `kmeans-params`, `current-batch-samples`, `kmeans-fit`, `kmeans-predict`, `kmeans-transform`, `kmeans-score`; DBSCAN: `dbscan-params`, `dbscan-fit`; single linkage: `single-linkage-params`, `single-linkage-fit`; spectral: `spectral-clustering-params`, `spectral-clustering-fit`, `spectral-clustering-fit-graph`; HDBSCAN: `hdbscan-params`, `hdbscan-fit`, `hdbscan-approximate-predict`, `hdbscan-membership-vector`, `hdbscan-all-points-membership-vectors`), `cuml/cluster/private/` (the bodies, their `/who` forms for the estimator wrappers, and the loader of `libcumlrkt_cluster.so`) |
| `cuml-metrics-lib/` | cuml-metrics-lib | `cuml/metrics` (`contingency-matrix` and its `contingency-table`, `adjusted-rand-score`, `silhouette-score`, `silhouette-samples`, `trustworthiness`, `r2-score`, `mean-squared-error`, `accuracy-score`), `cuml/metrics/private/` (the bodies, their `/who` forms, and the loader of `libcumlrkt_metrics.so`) |
| `cuml-preprocessing-lib/` | cuml-preprocessing-lib | `cuml/preprocessing` (`standard-scaler-params`, `standard-scaler-fit`, `standard-scaler-transform`, `standard-scaler-inverse-transform`, `standard-scaler-fit-transform`, and the `standard-scaler-result` struct), `cuml/preprocessing/private/` (the bodies, their `/who` forms, the private `current-scratch-elements`, and the loader of `libcumlrkt_preprocessing.so`) |
| `cuml-decomposition-lib/` | cuml-decomposition-lib | `cuml/decomposition` (`pca-params`, `pca-fit`, `pca-transform`, `pca-inverse-transform`, `pca-fit-transform`, and the `pca-result` struct; `tsvd-params`, `tsvd-fit`, `tsvd-transform`, `tsvd-inverse-transform`, `tsvd-fit-transform`, and the `tsvd-result` struct), `cuml/decomposition/private/` (the bodies, their `/who` forms, and the loader of `libcumlrkt_decomposition.so`) |
| `cuml-manifold-lib/` | cuml-manifold-lib | `cuml/manifold` (`umap-params`, `umap-fit`, `umap-transform`, `umap-fit-transform`, the `umap-result` struct, `tsne-params`, `tsne-fit`, `tsne-fit-transform`, the `tsne-result` struct, `spectral-embedding-params`, `spectral-embedding-fit`, `spectral-embedding-fit-graph`, `spectral-embedding-fit-transform` and the `spectral-embedding-result` struct), `cuml/manifold/private/` (the bodies, their `/who` forms, `curve.rkt`'s a, b fit, `support.rkt`'s `finite-real?`, `metric-code`, `rows-of` and `boolean->int` (from `hyperparameters.rkt`), shared by UMAP, t-SNE and spectral embedding, and the loader of `libcumlrkt_manifold.so`) |
| `cuml-linear-model-lib/` | cuml-linear-model-lib | `cuml/linear-model`: for each of `linear-regression`, `ridge`, `lasso` and `elastic-net`, its `-params` table, `-fit`, `-predict` and `-result` struct; `logistic-regression`'s table, `-fit`, `-decision-function`, `-predict`, `-predict-proba`, `-predict-log-proba` and `-result`; `mbsgd-regressor`'s table, `-fit`, `-predict` and `-result`; `mbsgd-classifier`'s table, `-fit`, `-decision-function`, `-predict` and `-result` |
| `cuml-linear-model-lib/` (private) | cuml-linear-model-lib | `cuml/linear-model/private/`: the bodies and their `/who` forms; `glm.rkt`'s `glm-predict`, `intercept-flag`, `alpha-value` and `real-value`, shared by the linear models; `elastic-net.rkt`'s `define-cd-result`, each coordinate-descent result struct with its predict; `native.rkt`'s `linear-model-label-jobs` and `current-label-classes-job` (tests count the label jobs by parameterizing it); `mbsgd.rkt`, both MBSGD estimators over one `sgdFit` job; the loader of `libcumlrkt_linear_model.so` |
| `cuml-ensemble-lib/` | cuml-ensemble-lib | `cuml/ensemble` (`forest-model`, a native model of its own struct type: `bytes->forest-model`, `forest-model->bytes`, `forest-model-predict`, `forest-model-predict-per-tree`, `forest-model-leaf-ids`, `forest-model-dtype`, `-n-trees`, `-n-features`, `-n-outputs`; `random-forest-classifier-params`, `-fit`, `-predict`, `-predict-proba`, `-predict-log-proba` and `-result`; `random-forest-regressor-params`, `-fit`, `-predict` and `-result`), `cuml/ensemble/private/` (the bodies; `random-forest.rkt`, the settings every random forest shares, as the fit jobs' last arguments, and the checks of X and of a result's importances and out-of-bag results; `host-bytes.rkt`, `with-host-bytes`, for bytes a job reads or writes; the loader of `libcumlrkt_ensemble.so`, which links Treelite and nvForest) |
| `cuml-svm-lib/` | cuml-svm-lib | `cuml/svm`: `svc-params`, `svc-fit`, `svc-decision-function`, `svc-predict` and the `svc-result` (binary) and `svc-multiclass-result` (k ≥ 3, its binary fits) structs; `#:class-weight`, `#:decision-function-shape`; `'precomputed` takes an n×n kernel matrix); `svr-params`, `svr-fit`, `svr-predict` and the `svr-result` struct (epsilon-SVR) |
| `cuml-svm-lib/` (private) | cuml-svm-lib | `cuml/svm/private/`: `kernel.rkt` (the kernel and solver settings and their refusals), `apply.rkt` (`float-matrix`, the square check, the column check and the shared apply job), `svc.rkt` and `svr.rkt` (the bodies and `/who` forms), `svc-result.rkt` (the binary result, which `multiclass.rkt`'s guard reads), `multiclass.rkt` (the multiclass result, the problem order, class multipliers, the host vote), `native.rkt` (the loader of `libcumlrkt_svm.so`, `svm-label-jobs`, `current-label-classes-job`) |
| `cuml-neighbors-lib/` | cuml-neighbors-lib | `cuml/neighbors`: `nearest-neighbors-params`, `nearest-neighbors-fit`, `nearest-neighbors-kneighbors`, `nearest-neighbors-kneighbors-graph`, `nearest-neighbors-radius-neighbors-graph` and the `nearest-neighbors-result` struct (brute force, ivfflat, ivfpq and rbc; the index a native model) |
| `cuml-neighbors-lib/` (private) | cuml-neighbors-lib | `cuml/neighbors/private/`: `nearest-neighbors.rkt` (the bodies, `/who` forms, `metric-code`, `algorithm-code` and the refusals of the N0 and N1 decisions), `native.rkt` (the loader of `libcumlrkt_neighbors.so`) |
| `cuml-core-lib/` (labels) | cuml-core-lib | `cuml/core/private/labels.rkt`: the label kinds, codes and class views every classifier shares, over a `label-jobs` struct of the family's `label_classes` and `label_encode` jobs (each family exports them with `CUMLRKT_LABEL_ENTRIES`, `shim/common/include/cumlrkt/label_entries.hpp`, and binds them with `define-label-jobs`, which also defines the family's `current-label-classes-job` parameter); `weight-view/who` (a device-vector or `#f`) and `y-rows/who` (y's length against X's rows); `y-targets/who` (a regressor's y, a device-vector of X's dtype: svr, mbsgd and the random forest); `class-weight-value/who` (`#f`, `'balanced` or a hash of positive finite reals); a device y's classes come from `label_classes`: `class-codes/who`, which refuses a y of one class, runs it on every device y (svc, the random forest classifier), `fit-labels/who` only for a class-weight hash on at least one row, so a one-row y meets the same class-weight refusals as a host y before the shim's two-row minimum; `classes-of-kind?` (each class a label of the kind: an exact integer for an integer device y, a real for a float one), which the svc result guards check |
| `cuml-core-lib/` (scalars) | cuml-core-lib | `cuml/core/private/scalars.rkt`: the hyperparameter checkers the families share, each converting to a flonum before it checks: `positive-value/who`, `nonnegative-value/who`, `finite-value/who`, `bounded-count/who` (`#:least`, default 1, to `int32-max`), `narrowed/who` (a value that overflows float32, or rounds to 0 there when `#:positive`), `flag/who` (`#t` or `#f`, as 1 or 0); and `drawn-seed`, a seed from `current-pseudo-random-generator` |
| `cuml-lib/` | cuml-lib | `cuml/main.rkt`, re-exporting `cuml/core`, `cuml/estimator`, `cuml/table` and every family; `cuml/table` (`table->device-matrix`, a `datasets-core` table to a device matrix, loading no cuML family or cuML native library); `cuml/private/` (`define-estimator` and `define-predictor` in `estimator-support.rkt`, the estimator wrappers: `kmeans`, `dbscan`, `agglomerative-clustering`, `spectral-clustering`, `hdbscan`, `standard-scaler`, `pca`, `truncated-svd`, `umap`, `tsne`, `spectral-embedding`, `linear-regression`, `ridge`, `lasso`, `elastic-net`, `logistic-regression`, `mbsgd-regressor`, `mbsgd-classifier`, `svc`, `svr`, `random-forest-classifier`, `random-forest-regressor`, `nearest-neighbors` (its `kneighbors` an `applied` clause over `gen:neighbors`), and `table.rkt`, the conversion's body) |
| `cuml-doc/` | cuml-doc | the one manual, `cuml/scribblings/cuml.scrbl` |
| `cuml-test/` | cuml-test | every Racket test, `cuml/tests/`, and the twin harness |
| `cuml-glmnet-test/` | cuml-glmnet-test | the glmnet parity tests, `cuml/tests/*glmnet*` and `cuml/tests/private/*glmnet-data.rkt`; a package of its own, licensed GPL-2.0-or-later and in no catalog, because glmnet is GPL and cuml-test stays Apache-2.0; it may require cuml-test's helpers, never the reverse (`lint/licence.rkt`) |
| `cuml/` | cuml | the meta package: cuml-lib and cuml-doc |
| `lint/` | cuml-lint | the `raco review` plugin for the test forms, `define-generics`, `define-hyperparameters`, `define/who`, `define-estimator`, `define-predictor`, `define-cd-result`, macro templates and constructor-renamed structs, the rule that an exported procedure taking `who` first, or one that only relays to its `/who` form, is a `define/who`, the rule that a test title carries no spec id, and `duplicates.rkt`, the copy check `review` runs: a procedure defined at a module's top level or in its `module+`/`module*` (`define` of a procedure head, curried or not, `define/who`, `define/contract`, or `define` of a `lambda`, `case-lambda`, `match-lambda` (any of `match-lambda`, `match-lambda*`, `match-lambda**` and their `match-λ` spellings), `const`, `curry` or `compose` form) whose body, after renaming its name and its bound variables by scope, appears in two files of one pool is refused; the renamed binders are formals (`lambda`, `case-lambda`, definition heads), internal definitions (`define`, `define-values`, `match-define`, `match-define-values`, `define/match`) in a body, scoped to that body alone (a `when`/`unless` test, a `cond` clause's test, the `case` subject and the binding clauses of `parameterize` and `with-handlers` read the enclosing scope; `case` datums are compared as written), the `let` family and named `let`, the patterns of every `racket/match` form that takes them (`match-forms` in `lint/private/patterns.rkt`, which records where each form's patterns sit and how its `let` forms scope them; `lint/tests/match-forms-test.rkt` checks it against `racket/match`'s own exports, read with `module->exports`, against its expansion for where the patterns sit (Racket must bind exactly a sample's pattern variables, so one pattern read as several binds the pattern's head too), and against Racket's evaluation of two two-binding samples of each `let` form for its scope (whether a right-hand side after its binder, and one before it, reads the binder or the formal of the same name), and against Racket's evaluation of each clause-taking form with a `(=> k)` failure id for that id's scope (its own clause's body and a `#:when` after it read it; the clause's pattern and a later clause read a formal `k` instead; a pattern variable named `k` shadows it in the body and that `#:when` only when bound outside every `or`, repeat (with what follows it in its list), `list-no-order` (a `hash-table` with a non-literal key is one) and the variable a `,@` splices, alone or as its spine's tail, when anything follows it in the matched list, with what follows it, which bind in an outer block where the failure id wins, except in a `vector` whose only repeat is of `_`; each row lints the sample Racket evaluates; `lint/tests/failure-scope-fuzz-test.rkt` checks the same rule on 250 seeded random patterns, under its own 120 s timeout, as `positional-access-test.rkt` is (`test-timeouts` in `lint/info.rkt`, which `raco test --timeout` does not override), and `racket lint/tests/failure-scope-fuzz-test.rkt --seed N --count M` runs a wider one locally), so a new `racket/match` form fails that test until it is classified), which bind what `racket/match` binds and are renamed as Racket renames them, both checked pattern by pattern against Racket's own expansion in `lint/tests/pattern-oracle-test.rkt` (each row's binders, as Racket reports them, renamed in the pattern and the body leave a copy; a renamed free name does not) (a quasiquoted pattern binds its unquoted names at any depth and its literals compare as written; `not` and `==` bind nothing; a legacy `struct` pattern binds its sub-patterns' names, not the struct's; `regexp`/`pregexp` bind their sub-pattern's; a `struct*` pattern's field ids compare as written; a repeat (`...`, `___`, `..k`, `__k`) binds nothing and compares as written; `(var id)` binds `id`, even `_`; `mlist` is a pattern like `list`; a `hash` or `hash*` `#:rest` pattern binds; `hash-table` binds its key and value patterns' names; `hash` and `hash*` key and `#:default` forms are expressions), and `for` clauses and fold accumulators (a clause keyword such as `#:when` or `#:do` and its form read the scope so far and bind nothing); the pools are `cuml-test`/`cuml-glmnet-test`, the libraries' `private/` directories, and `lint`/`scripts`. A free name compares by the binding its module's requires give it (`lint/private/imports.rkt` expands the requires alone, relative module paths anchored to the file (files would otherwise share a relative path's resolution) and its own submodules (`'m`, `(submod "." m)`, `(submod ".." m)`) named through the file, and asks `identifier-binding`; a require that does not expand, a relative path inside a form it cannot anchor (a user require transformer, `path-up`) and `relative-in` fail the lint, naming the file and the require), a reference to a module's own definition stays distinct, and quoted data compares as written, so only copies that mean the same thing match. Constants (`dtypes`, `grid` and the like) are per-file test data and are not compared. Known limits: a variable bound by `do`, `let/ec`, `for/vector #:length` or `for*/vector #:length`, a `syntax-parse`, `syntax-case` or `with-syntax` pattern, an internal `struct` or `define-syntax-rule`, a `define` inside a `begin` in a body, or a `define` in a `for` clause's `#:do` is not renamed, so it compares as a per-file name and a copy that uses one is missed; a user match expander that expands to a repeat, an `or` or a `list-no-order` is read as binding its variables inside a failure id's scope; in a form the lint does not know (a `with-` macro, say), a definition is scoped to the whole form; a `module+` whose requires import a different binding for a name the file's own requires already import fails the lint loudly, since its requires are expanded together with the file's (the same binding again passes). `licence.rkt`, which `review` also runs: no module or `info.rkt` of `cuml-test` (Apache-2.0) requires, `dynamic-require`s, `collection-file-path`s or depends on (by name, version or URL) a module of `cuml-glmnet-test` or the `glmnet` package (both GPL), or a path that lands in `cuml-glmnet-test`, so a helper the two test packages share lives in `cuml-test`; a package's name as data is not a reference. `lint/private/modules.rkt` holds what the lints and their tests share: `read-module`, `rkt?`, `write-module` and `with-temporary-directory`; `lint/tests/private/copies.rkt` holds the copy-check tests' `call-with-modules` and `copies`; `lint/tests/private/oracle.rkt` holds what the pattern and form oracles share: the binders Racket's expansion reports, a form's value as Racket evaluates it, a renaming, and the copy check's comparison of two procedures; `lint/private/patterns.rkt` holds the syntax walks the copy check and `no-positional-access` share: the table of `racket/match`'s pattern-taking forms, a `match` pattern's bound names, a binding clause list with its keywords and their forms dropped, and a quasiquote template's unquoted parts (by depth for data, at any depth for a pattern) |
| `shim/` | | the C++ shims, one shared library per family, and the test-only `libcumlrkt_probe.so` (`shim/probe`, a `TEST_ONLY` family) |
| `scripts/` | | the gate scripts, the binding census and its plan, and the repo's Resyntax suite (`resyntax-rules.rkt`, `cuml-recommendations`) |

Why several packages: a user who needs clustering installs and loads only
the clustering shim, and each family's native dependencies stay its own. A
family package depends only on base, raft and cuml-core-lib (and what it
truly needs), never on cuml-lib or another family. cuml-lib may also depend
on datasets-core, which no family or core may. `scripts/check-layout.rkt`
and `scripts/pkg-deps.sh` (`raco setup --check-pkg-deps --unused-pkg-deps`,
red on an unused dependency too) gate it. Family packages
export algorithm-specific procedures (`kmeans-fit`); bare algorithm names
(`kmeans`) are reserved for cuml-lib's estimator wrappers, and
`check-layout.rkt` holds the reserved list and checks the public modules of
the families and of cuml-core-lib against it.

## Owner rules

The racket-dev plugin's `style-rules` skill is the full list. The ones that
bite here:

1. **No explanatory comments in source.** Usage docs live in Scribble. A
   comment survives only for an invariant the code cannot show or a
   cross-boundary gotcha.
2. **Every failure is `exn:fail:cuml`**, a subtype of `exn:fail:raft`, with
   cuML's or the shim's message prefixed by the Racket caller's name and
   raft's `kind`. Shim messages never name `cuml_` entry points.
3. **Constructors are named after the type**, never `make-`; `->` for
   conversions; `define-syntax-parse-rule`, never `define-syntax-rule`;
   scoped native resources through `with-*` forms, never raw malloc/free.
4. **Contracts, not guards**, once contracts arrive; until then raft's rule:
   the shim refuses what memory safety needs, before the GPU is touched.
5. **`(only-in ...)` requires**, alphabetized; modules and C++ files at most
   500 lines.
6. **Test programs are quoted forms**, fixtures are files (`.py` twins).
7. **Every review finding gets a regression test** that fails without its fix.
8. **No lint suppressions** (`;; noqa`, `#|review: ignore|#`) in new code:
   teach `lint/review.rkt` the form instead. `#|review: ignore|#` stays on
   `info.rkt` files and pure re-export facades; the `no-noqa` gate allowlists
   the rest.
9. **Test titles say the law.** A `test-case`, `test-gpu` or `test-twin`
   title carrying a spec id, `(E4)`, `(S3, H1)`, `(L4-f)` or a leading
   `R2:`, is refused by the `review` lint (the penalty names `(L1)` and
   `(L2)` pass); ids and bounds' numbers live in `plans/` and the code.

## Architecture

### The shims (`shim/`)

One CMake project; `cumlrkt_family(<family> SOURCES ... TESTS ...)` in
`shim/cmake/Cumlrkt.cmake` builds `libcumlrkt_<family>.so` (hidden
visibility, `--exclude-libs,ALL --no-undefined`, no version script: RMM's
GNU-unique symbols stay exported, rkt-raft #10), its gtest binary, and adds
both to the `tidy` target; `NO_LIBCUML` (preprocessing) links
`raftrkt::headers` only, reading cuML's headers for the version. libcuml is an IMPORTED target (cuml's own CMake
config needs Treelite and nvForest configs the prefix lacks). Shared C++
lives in `shim/common/include/cumlrkt/` (`common.hpp`: the error slot,
`check_abi`, `libcuml_release`, `on_floats`; `api.h`: `CUMLRKT_API`;
`support.hpp`: `guarded`, `on_device`, `settle`, `with_cuda_errors` (in the
`in_device_scope` every device entry runs in, except the probe's and
`cuml_cluster_make_blobs`, which set up their own scope: a CUDA error that
cuVS's linked kernels throw as a plain `std::runtime_error` gets kind
`'out-of-memory` when it names `cudaErrorMemoryAllocation`, else `'cuda`, U-N31),
the shape and bound checks,
`require_basis`, the bound on raft Lanczos's n·ncv basis, and
`require_lanczos_rows`, the 2(nev + 1) rows below which cuVS's Lanczos
reads past its basis, both shared by spectral clustering, UMAP's spectral
init and spectral embedding;
`graph.hpp` with `common/src/graph.cu`, linked into cluster and manifold:
the COO graph checks of spectral clustering and spectral embedding
(`checked_graph`, `require_samples`, `scan_graph`, `fault_message`,
`require_sound_graph`);
`largest_positive.hpp` with `common/src/largest_positive.cu`, linked into
manifold: `make_largest_positive`, sklearn's sign rule on a row-major matrix
in place;
`r2.hpp` and `r2.cuh`: `r2_of`, which metrics and ensemble each compile, so that
an out-of-bag score is `r2-score`'s bit for bit;
`limits.hpp`: the index and squared-norm bounds; `rows.hpp` with
`common/src/rows.cu`, linked into every family: `first_large_row`,
`first_large_l1_row`, `total_spread`, `first_zero_row`, `first_non_finite`,
`first_large_element` and `first_row_unlike_first`; `support.hpp`'s `require_finite` and
`require_magnitudes` are the element scans with their messages, and
`require_unlike_first` refuses rows that all equal row 0 (the manifold gtest
binary compiles `rows.cu` itself to call it);
`transpose.hpp` with `common/src/transpose.cu`, linked into decomposition
and manifold: `to_columns` and `to_rows`, the row-major and column-major
copies, and `scaled_copy`, a copy times a power of two; `device.cuh`: the `each` loop and its device helpers). The
manifold family's `manifold_support.{hpp,cpp}` holds the scans UMAP and
t-SNE share (`float_rows`, `require_rows_fit`, `require_scanned`,
`require_converged`); `spectral_checks.hpp` holds spectral embedding's
post-solve scans, header-only so the gtests reach them, and
`spectral_residual.{hpp,cu}` the graph path's eigen-residual and weight span
(B3-y), compiled into the gtests too. The linear-model family also reads
cuML's header-only qn solver (`cpp/src/glm/qn/`, the flake's `cumlSrc`, passed
as `CUML_SOURCE_DIR`, which `nix develop` exports; configure fails unless its
`VERSION` is the linked libcuml's): `weighted_softmax.cuh` adapts its softmax loss to read
the row weights, and `logistic_softmax.{hpp,cu}` runs it under qn's own
L-BFGS/OWL-QN (`qn_fit`) for a weighted fit of 3 or more classes (#124); every
other fit calls libcuml's `qnFit`.

The ensemble family also links Treelite and nvForest, whose libraries and
headers `nix/ensemble-deps.nix` supplies. Treelite must be the version
libcuml is built with (cuML's `cpp/cmake/thirdparty/get_treelite.cmake`): a
fitted `treelite::Model` passes from libcuml's copy of Treelite to ours, so
its class layout must match. `treelite_crossing_test.cpp` compares the
version libcuml stamps on a model with our headers', and
`plans/layout.md` (leg E0) has the evidence and the rules for a handle.
nvForest's headers come out of the wheel rkt-raft pins for `libnvforest.so`.
A RAPIDS bump moves both.

Each family exports `cuml_<family>_last_error`, `_last_error_kind`,
`_check_abi` and `_libcuml_version`, which the shared Racket loader binds by
name, plus its entry points. Each library has its own thread-local error
slot (an inline function's static, per shared object under hidden
visibility).

### Native models

A fitted model whose state cuML keeps in C++ is a `cumlrkt::model`
(`shim/common/include/cumlrkt/model.hpp`), published with `publish_model` as
a raft deposit owner. Region 0 is its anchor, a one-int32 device array
holding its `model_kind` code; the other regions are the model's arrays.
The SVM family keeps no native model: the fit copies `SvmModel`'s buffers
into a deposit and frees them in the call. The neighbors family keeps a
`neighbors_model` (kinds ivfflat, ivfpq, rbc) for approximate fits; brute keeps
none. Every fit deposits a float32 copy of X.

Native side:

- Each family library defines its own `model_kind` constants, a code and a
  name (the probe's are in `shim/probe/src/probe_kinds.hpp`, the cluster
  library's `hdbscan` kind in `shim/cluster/src/cluster_kinds.hpp`). A
  library's registry sees only its own models, so an anchor from another
  library reads as another array.
- A family can give its model its own struct type:
  `deposit->native-model`'s `#:make` receives `native-model`'s six fields
  (`forest-model` in `cuml/ensemble/private/forest.rkt`).
- Each family library exports its own release job
  (`cuml_cluster_model_release_job` for the cluster library), which a
  `native-model`'s release procedure calls with the anchor.
- raft releases the owner once, on its reaper, with the device set and the
  creating handle alive, whichever is dropped first (`rr_resources` and
  `rr_buffer` alias the handle and declare it before the owner).
- A job pins every buffer passed as a `view`, so a call takes the anchor as
  a `view` and the model it finds outlives the call.
- `use_model(anchor, name, kind, call_stream)` refuses another array,
  another kind or a released model. The use holds a shared lock and
  synchronises `call_stream` before it unlocks, so the lock covers every
  kernel the call queued against the model.
- `release()` takes the lock exclusively and calls `drop()`, which frees the
  opaque members only, on the creating handle's stream, never a published
  region.
- The registry is never destroyed (`never_destroyed<T>()` in `common.hpp`):
  raft's reaper can delete models after static destructors run at exit.
- No pointer to caller memory survives the creating call; anything the model
  reads later is copied or owned.
- nvForest allocates from CUDA's default pool, which keeps freed memory from
  raft's pool: `forest`'s `drop()` and a failed load trim it. raft's pool
  counter cannot see a forest, so its memory laws read NVML.

Forest bytes (`shim/ensemble/src/`): Treelite's reader and nvForest's
importer check no size and no index, so `scan_forest` runs before both.
`forest_scan.cpp` walks the bytes; `structure` (`forest_structure.cpp`)
checks a `model_view` and its `tree_view`s, and `check_forest`
(`forest_view.hpp`) runs it over a `treelite::Model` that did not come from
our bytes. A new way in goes through `forest`'s constructor, which takes a
`std::unique_ptr<treelite::Model>`. Host bytes cross through
`cumlrkt/host_bytes.hpp`: a job gets a ticket, looked up in a registry, so a
killed Racket thread cannot free bytes under it.

Fitting a forest (`forest_fit.hpp`): libcuml grows trees in an OpenMP region
that catches nothing, so an exception there ends the process, and a wrong code
or option writes out of bounds. Reach `ML::fit_treelite` through `fit_alone`,
which holds one lock for each device from the checks (`forest_fit_checks.cpp`)
until the forest is published. Allocate nothing for a fit outside it: that could
be the memory that another fit's trial found. Inside it, `grow` allocates every
block that the fit will (`forest_fit_footprint.hpp`), frees them and fits. A new
allocation in libcuml must join that list: `forest_fit_memory_test.cpp` compares
it with the peak. `fit_alone` trims raft's pool once the training data are freed;
trim elsewhere through `trimmed_when_full`, never between a trial and its fit. Run a fit that may
break these rules in a process of its own.

A regression's targets can spoil its forest without a word, so
`forest_target_checks.cpp` refuses those that X's dtype cannot split, or has
`'mse` fit them less their median, which `grow` adds back to the leaves
(`training::centre`: read a model's leaves only after that). Equal targets are
centred for every criterion, so their importances are 0. The rules and their
margins are in `plans/layout.md`, leg E3. A new criterion needs its row in
`criterion_of` (`forest_options.cpp`), its terms and its deviance there.

With `oob-score`, `run_region` also allocates libcuml's marks, a bool for each
row and tree, and `out_of_bag` (`forest_oob.hpp`) reads them once the forest is
finished and before anything is published. All of it runs in the fit's turn, so
use `then_trimmed` there and not `trimmed_when_full`, and count what it allocates
in `oob_bytes` (`forest_fit_footprint.hpp`): `forest_oob_memory_test.cpp` compares
that with the whole call's peak.

Prediction (`forest_predict.hpp`): nvForest indexes in uint32 and returns
garbage when a row's outputs do not fit a block's shared memory, without a
word. Call it through `predictor<T>`, which holds the limits
(`forest_limits.hpp`) and the path for wide outputs (`forest_leaves.cu`), and
compare answers with Treelite's own prediction after
`dirty_default_pool`: a clean pool hides the fault.

Racket side (`cuml/core/private/model.rkt`, a `native-model`):

- `native-model-release!` frees at once, under any resources; a second
  release returns at once while the first runs.
- The releasing thread claims the model by storing itself in the state. A
  raise rolls the claim back to live. A release that finds the claim held by
  a thread that is no longer running (killed or suspended) takes it over and
  runs the native release again, which is idempotent.
- A break during a release lets the release finish, then is delivered.
- `with-native-models` checks every binding before it holds any model and
  releases on every exit. Control that jumps back into its body (a generator
  resume) is refused, not re-acquired.
- An unreleased model is freed by the collector once the model and every
  region taken from it are gone. Its opaque bytes are phantom bytes,
  reachable from the model and from each region, so GC pressure counts them
  until the native owner can go.

### The downstream rules, inherited from rkt-raft

rkt-raft's AGENTS.md, "The frozen downstream interface" and the decisions of
L1d, #21/#32 and #22, is binding. In short: compile against rkt-raft's
`packages.rapids` and `packages.raft-dev` only (RAFT has no versioned
namespace); check the ABI tag at load (`raftrkt::require_abi` against
`raft-abi-pointer`); run each entry inside `raftrkt::translate_exceptions`
over the library's slot; select the handle's device (`device_scope`) and
refuse arrays on another (`require_on_device`); read arrays only through
`view.hpp`; allocate outputs with raft's constructors on the call's
resources, or deposit outputs sized by the call (`raftrkt::deposit`,
`with-deposits`); synchronise the handle's stream on every exit
(`sync_guard`); run every call that can run long as a job
(`raftrkt::run_job`, bound with `define-job ... #:exn exn:fail:cuml`), and
use `status-checker` (with `with-array-views #:resources`) for short calls
only.

A short (atomic) call is for sub-millisecond work only; anything longer is a
job.

The pin is rkt-raft 0.3 as ported to RAPIDS 26.12. cuml-neighbors-lib,
cuml-lib, cuml-test and cuml-doc declare 0.3; the other packages still
declare 0.2, which 0.3 satisfies. 0.3 adds CSR deposits (`raftrkt::deposit_csr`,
`deposit->device-csr-matrix`) and cuts a native message to its first
non-blank line (raft #69).

Synchronise the handle's stream before `raftrkt::deposit`, so only scalar
writes follow the publish: a fault that surfaces in a later sync raises with
the outputs already published, held by the record until a collection.

### Racket

`cuml/core/private/native.rkt`'s `load-family` loads
`<family>/native-libs/libcumlrkt_<family>.so`, binds the four common entries,
builds the family's `status-checker` with `#:exn exn:fail:cuml`, runs the
ABI check and returns a `cuml-family`. A family's
`cuml/<family>/private/native.rkt` calls it at instantiation, so requiring
`cuml/<family>` performs the handshake. The library is staged into
`cuml-<family>-lib/cuml/<family>/native-libs/`: by the dev shell, by
`nix run .#copy-native-libs`, or by the collection's pre-installer
(`cuml/<family>/info.rkt`) from `$CUML_NATIVE_LIB_PATH/lib`. Staging writes
a temp file and renames it over the old library, never in place: rewriting a
library that a live process has mapped faults that process. rkt-raft's
catalog arc (rkt-raft #24) will ship raft as a `raft-x86_64-linux` natipkg;
the families will follow once it lands.

## Adding an algorithm family

- [ ] `cuml-<family>-lib/`: `info.rkt` (`collection 'multi`, deps base, raft,
      cuml-core-lib), `cuml/<family>.rkt`, `cuml/<family>/info.rkt` with
      `pre-install-collection`, `cuml/<family>/private/install-native.rkt`
      (`native-pre-installer`) and `private/native.rkt` (`load-family`).
- [ ] `shim/<family>/{include/cumlrkt/<family>.h,src,tests}` and one
      `cumlrkt_family(<family> ...)` line in `shim/CMakeLists.txt`.
- [ ] A hyphenated family keeps its hyphen in Racket (package
      `cuml-linear-model-lib`, collection `cuml/linear-model`) and replaces
      it with `_` everywhere native: the shim directory and CMake family
      (`linear_model`), the library (`libcumlrkt_linear_model.so`), the C
      prefix (`cuml_linear_model_`) and the census lookup. `native-name` in
      `install-native.rkt` is the one rule, which `native.rkt` and
      `scripts/check-bindings.rkt` require; only `flake.nix`'s
      `stageNativeLibs` repeats the replacement.
- [ ] `families` in `flake.nix` (staging, packages list).
- [ ] cuml-lib: dep, `implies`, re-export in `cuml/main.rkt`.
- [ ] The hyperparameters as one `define-hyperparameters` table
      (`<algorithm>-params`), the entry points as `define/who` with
      `#:hyperparameters <algorithm>-params`; symbol-to-code tables are
      `define-codes` (-1 for an unknown name), beside it in
      `hyperparameters.rkt`.
- [ ] The estimator wrapper in `cuml-lib/cuml/private/<algorithm>-estimator.rkt`,
      one `define-estimator` over the table and the family's `/who`
      procedures (so errors name the generic), re-exported from
      `cuml/main.rkt`, its bare name in `reserved-names` in
      `scripts/check-layout.rkt`.
- [ ] The family's package in the `pkg-deps` gate (`.racket-dev.rktd`).
- [ ] A chapter in `cuml-doc` and its examples.
- [ ] Tests in `cuml-test/cuml/tests/` (GPU smoke, memory, a Python twin in
      `python/`), gtests in `shim/<family>/tests`.
- [ ] All gates green, including `gpu` and `check`.

For a classifier:

- *Labels.* y is an integral device vector or a host list of reals,
  strings or symbols; the result keeps the sorted `classes`, and predict
  returns y's kind. `define-predictor`'s accuracy scorer encodes labels
  through the result's `prop:label-codes`, a label outside `classes`
  counting as wrong.
- *QN check.* A gate against iteration cutoffs and solver collapse, not
  an accuracy promise.
- *Softmax gauge.* Tests centre k > 2 intercepts, and l1 or `'none`
  coefficients, before comparing.
- *No sample weights.* `define-estimator` and `define-predictor` take
  `#:no-sample-weight` for a fit that has none (`sgdFit` has none): the
  estimator's `fit` offers no `#:sample-weight`; `score`'s stays, it is the
  scorer's.

For SVMs (`svc.rkt`, `svr.rkt`; the full rules are `plans/layout.md`'s V0 and V1 sections):

- *svm-ownership.* `svcFit`'s and `svrFit`'s model is guarded by `model_guard`
  (`svm_model.hpp`), whose destructor calls `svmFreeBuffers` on every path;
  `copy_out` moves the support vectors (row-major), support, dual
  coefficients and intercept into raft buffers, and predict rebuilds a
  borrowed `SvmModel` with `rebuilt`. `ownership_test` pins that the
  rebuilt model's decisions are bit-identical to cuML's own.
- *svm-labels.* y goes through `cuml/core/private/labels` with
  `svm-label-jobs`: at least two classes; k = 2 is the binary fit,
  `classes[1]` positive; predict is `classes[1]` where the decision is at
  least 0.
- *svm-multiclass.* k ≥ 3 is p binary fits run from Racket over
  `cuml_svm_svc_fit`'s row selection (n-classes, negative, positive;
  negative −1 is one class against the rest): OvO pairs (i, j), i < j, in
  order, each fitting classes[j] as positive on its rows; OvR one fit per
  class on every row. The shim gathers the rows (G[rows, rows] for kernel 4)
  into V0's column copy, so a pair's bits are the fit on its rows, and maps
  support back to rows of X; each estimator is an `svc-result` with classes
  `'(0 1)`. `'scale` γ is per binary fit. Class weights are global and fold
  into the weights as fl_T(double(w)·c) (`'balanced` c =
  fl_T(n/(k·n_c)), n_c unweighted; a hash value's c its double).
  The vote runs on the host in flonum ops in numpy's order (Python's
  `_ovr_decision_function`; a pair votes for its second class where
  d ≥ 0), float64 for ovo and X's dtype for ovr; predict takes the first
  maximum. A sub-fit's refusal names rows of X and ends "; fitting class A
  against class B" (or "against the rest").
- *svm-gamma.* `'scale` is 1/(d·var), var the variance of all of X's
  elements in double two-pass, rounded once to the dtype; `'auto` is 1/d.
  Python cuML's var is CuPy's `X.var()`, which reduces in the dtype, so
  the two variances can differ by one ulp of the dtype and γ with them.
- *svm-bounds.* Every refusal comes before `svcFit` allocates: finite X,
  row squared norms at most `most_row_norm<T>`, and the kernel bound
  (`kernel_checks.hpp`) at most `most_kernel_value<T>` (linear, poly) or
  `most_kernel_exponent<T>` (rbf, sigmoid), and a cache-size whose
  `raft::cache::Cache` index fits int32 (`require_cache`); C, tol, coef0 and gamma are
  checked after narrowing to T with round-to-nearest (`require_narrowed`), at fit and at
  predict; at predict cache-size is only refused when not positive (on the double) or not
  finite in T, with no cache-index check, since `svcPredict` builds no `raft::cache::Cache`;
  instead predict refuses an X whose kernel tile, `svcPredictX`'s n_batch × n_support
  (`predict_tile_elements`, mirroring its batching in T), overflows int32
  (`require_predict_tile`; the cuVS source that indexes it is not in the store), and an intercept
  that is not finite or whose |b| plus the decision bound (`decision_bound`: the kernel bound for
  linear and poly, Σ|dual| for rbf and sigmoid, max|Kᵢⱼ|·Σ|dual| for kernel 4) exceeds
  `most_kernel_value<T>` (`require_intercept`); a negative weight, a class with no positive penalty
  fl_T(C·wᵢ), a row whose fl_T(C·wᵢ) overflows, and one or three classes are refused,
  never fitted. The shared steps live in `svm_fit.hpp`.
- *svm-precomputed.* Kernel 4: X is the n×n symmetric finite kernel matrix,
  passed to `svcFit`/`svrFit` without a column copy; support vectors are not
  stored (`support-vectors` #f, three deposit regions); predict takes m×n
  rows and the shim gathers `support`; degree, γ and coef0 are validated,
  never resolved (`gamma` #f); the row-norm and kernel bounds become
  max|K|·ΣCᵢ (fit) and max|K_test|·Σ|dual| (predict), both ≤
  `most_kernel_value<T>`; `ownership_test` pins the rebuilt struct with
  `support_idx`.
- *svr-targets.* y is a device-vector of X's dtype, finite, with
  max|yᵢ| ≤ fl(`most_kernel_value<T>` − ε), the one bound the refusal and its
  row search share (`require_targets`); ε is finite and
  at least 0 after narrowing; a fit whose first SMO gap
  (`svr_initial_gap<T>` over the rows of positive penalty) is below fl_T(tol)
  would have no support vectors and is refused before `svrFit`, exactly.
- *svm-twin.* `python/svc_twin.py` and `python/svr_twin.py` (ops `cuml-fit`,
  `sklearn-fit`, `params`; svc also `cuml-multiclass-fit`, `cuml-pairs-fit`,
  `sklearn-multiclass-fit`, `ovr-decision` and `class-weight`) through `twin_common`; cuML is bitwise, sklearn at
  2× the p5 measurement. `'scale` γ is bitwise only up to the variance's
  one rounding (*svm-gamma*): T2 is γ = 1/(d·v) for a v within one ulp of
  the dtype of Python's `X.var()`, which the twin records; where the γs
  differ, T1 runs with our γ passed to Python as a number.

For neighbors (`nearest-neighbors.rkt`; the full rules are `plans/layout.md`'s N0 section):

- *nn-float32.* Everything is float32: a float64 X or query is narrowed on
  the device (`narrowed_rows`, round-to-nearest-even, subnormals and ±0
  kept, any strides), and distances are float32.
- *nn-ties.* cuVS orders neighbours at equal distance differently from run to
  run; tests compare indices with `tie-equal?` and distances bitwise.
- *nn-self.* Without X the search takes k + 1 and `drop_self` removes the
  entry whose index is the row's own, else the last; every index is then
  checked in 0..n−1 (`require_in_range`).
- *nn-bounds.* Before cuVS: `require_index` on X, the query and the result;
  finite rows; squared norms at most 2¹²⁵ whatever the dtype; under cosine a
  squared norm at least d·FLT_MIN, under correlation a centred squared norm
  at least 4γ_{d+2} of the squared norm, under Jensen–Shannon no negative
  entry, under Minkowski p > 2 (2M)^p·d at most FLT_MAX/4. A float64 X is
  checked for finiteness and squared norm in float64, then every check runs
  on its narrowed copy, and a float64 query's M is the narrowed one, so
  kneighbors never refuses a result fit accepted.
- *nn-js-nan.* After a Jensen–Shannon search `zero_nan` sets a NaN distance
  to 0: cuVS rounds J below 0 for near-identical rows (U-N10).
- *nn-twin.* `python/neighbors_twin.py` (ops `cuml-kneighbors`,
  `sklearn-kneighbors`, `params`, `cuml-rbc`, `fit-method`, and `ivf-raw`, a
  record of U-N11, U-N12 and U-N14, not parity): Python cuML bitwise up to ties
  (`algorithm='brute'`) except a Jensen–Shannon NaN, which must be our 0;
  sklearn within the referee's ε. Ops `cuml-graph` and `sklearn-graph` do
  the same for the graph: indptr and data bitwise, indices up to ties.
  `cuml-radius-graph` (rows sorted; Python's rows ⊆ ours, equal on
  well-scaled data), `sklearn-radius-graph` (distance mode; differences only
  at band pairs) and `rbc-radius-raw` (a record of U-N24 and U-N25, not
  parity) do the radius graph.
- *nn-graph.* `kneighbors-graph` is kneighbors' job with `layout` 1
  (connectivity) or 2 (distance): `graph_of` checks every index in 0..n−1
  before narrowing it to int32, writes indptr i·k and data as the distances
  or 1.0f, and `raftrkt::deposit_csr` publishes an m×n CSR of int32 indptr
  and indices and float32 data, rows in neighbour order, zeros kept (Python
  cuML's dtypes). `require_index` on the result already bounds m·(k+1) and
  n·d by 2³¹−1.
- *nn-index.* `index` is a `native-model` from `deposit->native-model/who`
  (kind `'ivfflat`, `'ivfpq` or `'rbc`; `#f` under brute force). Native
  side, `neighbors_model` (`neighbors_model.hpp`) owns the `ML::knnIndex` or
  the rbc index (an `rbc_index` that owns the integer handle and calls
  `rbc_free_index`) and records n, d, metric,
  p and algorithm. Every refusal comes before the build; the build is the
  job's last step before the deposits, and `unique_ptr` frees the index on
  any throw before `publish_model`. rbc_build_index loses its index on a
  throw (U-N15), so every input its build refuses is refused first. Freed by
  `native-model-release!`, `with-native-models` or the collector (phantom
  bytes from `opaque_bytes()`, a lower bound). kneighbors checks the index
  against the result before any search: `#f` exactly under `'brute`, else a
  live model of the fit-method's kind (`live-anchor/who`), and natively the
  model's n, d, metric and p against the result's, then the device pointer
  of the rows it was built on against the result's X (the index's release
  procedure holds that X until the index is released, so the pointer is
  unique while the index can be searched). The estimator's refit leaves
  the previous index live.
- *nn-ivf.* IVF takes euclidean, sqeuclidean, cosine and inner-product
  (correlation refused, U-N14); ivfflat refuses cosine on 1 column before
  the build (U-N22). ivfpq refuses M times n-bits off a multiple of 8
  before the build, with M #f read as cuVS's own pq_dim heuristic
  (`cuvs-pq-dim`, `cuvs_pq_dim`; U-N21). The method table (`index-methods`)
  names each algorithm's metrics, default nprobe and build checks. After
  every search `ivf_finish` refuses a row holding a non-finite distance
  (padding, U-N11), then `sort_rows` stable-sorts each row (descending
  under inner-product; U-N12). No seed: IVF fits are not reproducible, so
  IVF tests use recall bars (`neighbors-recall`), never twins. An ivfpq
  search can fail with a raw CUDA error that depends on earlier calls in
  the process (U-N23); it arrives as an `exn:fail:cuml` of kind `'cuda`.
  ivfpq also refuses fewer rows than its codebooks need, by Python's rule
  (`check-codebook-rows`, `require_codebook_rows`; U-N29).
- *nn-rbc.* d ≤ 3 (refused at fit); when the searched width (k, k + 1 in
  self mode) exceeds the lesser of ⌊√n⌋ and 1024 (`most_rbc_width`; rbc
  returns garbage rows above it, U-N20) the search is brute force on the
  fitted rows and `fit-method` stays `'rbc`. Exact to N0's L2 ε, not exactly (U-N16).
  `'auto` is rbc on 2 or 3 columns under euclidean or haversine with
  n-neighbors² ≤ n, else brute (Python's rule).
- *nn-radius.* `radius-neighbors-graph` (`radius.cpp`, `radius_graph.cpp`,
  `radius_device.{cu,hpp}`; the result and model checks are kneighbors'
  `checked_result` in `result_checks.hpp`) takes euclidean on at most 3
  columns under any fit: an rbc fit's index, else a temporary
  `built_rbc` index held by `rbc_index`. cuVS's ball-cover search drops true
  neighbours (U-N24) and reads padding as neighbours once fl32(r)² ≥ 2⁶³
  (U-N25), so it runs at r′ = fl32(r) ⊕↑ δ, δ = `pruning_allowance`
  ((4√γ_{d+3} + 2⁻¹⁹)·M_X + 2⁻²⁰·r + 2⁻⁷⁰, M_X the largest fitted row
  norm: only the build's `R_radius` and `R_1nn_dists` are expanded L2, over
  fitted rows, and query–landmark distances are unexpanded, so a far query
  row moves no other row's allowance; 2⁻⁷⁰ covers subnormal squares),
  and its candidates are kept by the exact float32 test
  fl32(Σ fl32((q−x)²)) ≤ fl32(fl32(r)²) (Python cuML's membership,
  bitwise), self dropped by index. Pass 1 counts candidates, which are
  batched to 2²⁷ per pass-2 call; kept counts are scanned to int32 indptr,
  the fill sweep re-runs pass 2 (or reuses a single batch), and one sort by
  row·2³² + column leaves rows ascending. Refusals in order: layout, metric
  code, radius (S3), algorithm and model, the fitted rows (≤ 3 columns),
  the query, then r′ ≥ 3037000448 (S7) before the index build, and more
  than 2³¹ − 1 entries after the counting sweep (S8). Racket refuses R1–R9
  first (radius re-checked from the result's `radius` field).
  `built_rbc` (every rbc fit and every temporary index) builds inside a
  `front_padded_window` (`front_padded.hpp`): cuVS reads `R_1nn_dists[-1]`
  when landmark 0 owns no rows, duplicated or not (U-N28), so for the build
  only the current device resource is a `front_padded_resource` over the
  previous one, which puts a zeroed 256-byte pad before each allocation and
  strips it on free. rmm 26.12's `device_buffer` (under every
  `device_uvector` and raft mdarray) keeps an owning `any_resource` copy of
  the resource it allocated from: a `resource_ref` converts to `any_resource`
  by copying its referent (CCCL `basic_any_value.h`, `__convert_from`), and
  raft's workspace resources and rmm's `thrust_allocator` hold copies too. So
  a buffer frees through the resource that allocated it, whatever is current
  then: another job's buffers allocated in the window are padded and free
  correctly, buffers from outside it never see the pad, and the padding
  resource (a `shared_resource`) lives until the last index buffer goes. A
  static mutex keeps windows from overlapping, so each restores the resource
  it replaced. Left open: a `get_current_device_resource_ref()` taken on
  another thread before the swap and copied after it, rmm's own hazard for
  any `set_current_device_resource`. raft's mdarray policy also keeps a
  non-owning `device_async_resource_ref` taken inside the window, which names
  the restored slot afterwards: harmless while cuVS never reallocates or
  copies an index member through that policy after the build, so re-check it
  on a cuVS bump.
- *nn-struct.* `struct-out nearest-neighbors-result` stays, and kneighbors
  re-scans the fitted rows: raft 0.3's `with-array-views` hands a native call
  a writable view of the result's X, so a result's rows can change after fit
  whether or not the constructor is exported.

For MBSGD (`mbsgd.rkt`; the full rules are `plans/layout.md`'s L5 section):

- *mbsgd-unstaged.* X goes to `sgdFit` as given, copied column-major (it
  mutates X and y). The steps scale with X, so the docs say to standardise
  it; the scale law (X·2^k, alpha·4^k or 2^k, eta0·4^-k gives coef·2^-k)
  is exact for `'constant` and `'invscaling` only.
- *mbsgd-gate.* After the solve, a non-finite iterate or an objective that
  ends above F_start·(1 + 0.025) + A + floor, F_start the zero model's, is
  refused with "lower #:eta0". A = 3.5·k·eta0·(α·r)², k the fitted
  coefficients (d, +1 with fit-intercept), r the l1 share (1, l1-ratio, 0),
  admits an l1 or elastic-net fit oscillating about a zero optimum. The
  floor (1e-12·F_start + 10·ε_T²·mean(y²), classifier 1e-12·F_start) admits
  a constant y. The gate catches blow-ups and fits ending above
  F_start·1.025 + A, A at most 4·F_start for the classifier and
  0.25·max(1, k/800)·F_start for the regressor under l1 or elastic-net;
  where F_start ≤ m·floor, m 32 in float64 and 1 in float32 (round-off: a
  constant y, whatever its mean's rounding), A is at most 0.25·mean(y²),
  the zero model's loss without an intercept. With fit-intercept a
  regressor's l1 or elastic-net fit at round-off is instead judged against
  b = ȳ, w = 0: it is refused, "y is constant to round-off and ...; lower
  #:eta0 or #:alpha", unless every |w| ≤ 2·eta0·α·r, two penalty steps,
  and |b − ȳ| ≤ 1e-6·|ȳ|. At round-off with fit-intercept a regressor
  under any penalty is also refused, "y is constant to round-off and the fit's predictions
  are off by …; lower #:eta0 or #:alpha" ("lower #:eta0" without an l1
  share), when √loss > 2⁻¹⁰·|ȳ| + √floor, loss the unpenalised mean
  squared error. Under none, l2 or elastic net with l1-ratio 0 the
  objective bound already implies this one (√loss ≤ 5.8·√floor in f64,
  1.42·√floor in f32), so in practice only l1 and elastic-net fits meet
  the message. R² there measures rounding, not the fit: a fit within a
  few ε·|ȳ| of ȳ passes at any R² (f32 R² −2.08 at 6.2e-7·|ȳ|, f64 −1.84 at
  4.4e-15·|ȳ|, pinned accepted in `mbsgd-gate-round-off-predictions-test`).
  An l1 fit oscillates about a constant by about eta0·α·r·√d whatever
  |ȳ|, so below |ȳ| ≈ 2¹⁰·eta0·α·r·√d (2e-4 at the defaults on
  standardised X, d = 4) an inexactly fitted constant is refused by this
  bound (f64 y ≡ 1.1e-4 pinned refused there).
  The Racket tests restate `gate_floor_share`, `gate_round_off_factor`,
  `gate_round_off_start` (per dtype), `round_off_coef_steps`,
  `round_off_intercept_share` and `round_off_prediction_share` as literals
  in `mbsgd-gate-data.rkt`; the `gate-constants` gate fails when they
  differ from `mbsgd_checks.hpp`. An infinite objective is
  refused whatever A. Above round-off a regressor whose loss without the
  penalty ends above F_start·1.025 + min(floor, .025·F_start), a fit worse
  than the zero model (with an intercept, in-sample R² below −.025 −
  min(floor/F_start, .025), at worst −.05), is refused with "the loss rose
  ...; lower #:eta0" (L5-d, F10-C, F10-R, F10-W). Before the solve, with
  the sums the solver makes in X's dtype bounded in double: a y whose
  F_start or floor is not finite, or with fit-intercept whose Σ|y| exceeds
  a quarter of the dtype's largest value, is refused with "rescale y"; an
  X column whose Σ|x| does, with or without fit-intercept, with "rescale X"; and
  m·Σ|y − ȳ| above it (m = max|x|, doubled with fit-intercept) with
  "rescale X or y", a bound stricter than needed when batch-size < n.
- *mbsgd-labels.* Codes by sorted class, exactly 2 classes; `'hinge` trains
  on -1/+1; the `'log` and `'hinge` intercepts are a penalised ones column
  in the copy; predict thresholds the decision at 0 (`'log`, `'hinge`) or
  0.5 (`'squared-loss`).
- *mbsgd-twin.* Bitwise against Python cuML through `python/mbsgd_twin.py`'s
  ops `cuml-reg`, `cuml-clf`, `fit-sgd` (the corrected classifier) and
  `permute` (a seeded shuffle); every op copies X and y first, since Python
  mutates the caller's arrays.
- *mbsgd-no-n-iter.* `sgdFit` returns no epoch count, so the results have
  no `n-iter`; tests observe early stopping only as fit(m) = fit(m + 50).

## Build and test

```bash
nix develop                        # the GPU shell; first entry provisions
nix flake check --max-jobs 1 --cores 4   # the CI-equivalent; GPU cases print SKIP
scripts/gpu-suite.sh               # on the GPU host: gtests (+ ASAN/UBSAN, memcheck),
                                   #   memcheck without *DeathTest*, whose child never ends there,
                                   #   and *TwoStreams*, which may crash it (#226);
                                   #   LD_BIND_NOW load, raco tests with the twin, the
                                   #   census; red on a SKIP not in allowed-skips.txt
scripts/timed-tests.sh cuml-test cuml-glmnet-test   # raco test, 180 s a file, listing those over 45 s
scripts/render-docs.sh <dir>       # the manual, red on any warning, broken or missing link
scripts/pkg-deps.sh <pkg> ...      # raco setup's dependency check, red on an unused one too
nix run --max-jobs 1 --cores 4 .#copy-native-libs   # restage the shims after a C++ change
cmake -S shim -B shim/build -G Ninja -DBUILD_TESTING=ON   # the shims' inner loop
```

`nix develop` exports `CUML_SHIM_TESTS`, `CUML_SHIM_SANITIZED_TESTS` (the
gtests built with `-DCUMLRKT_SANITIZE=ON`), `CUML_ASAN_OPTIONS`,
`CUML_UBSAN_OPTIONS`, `CUML_CUDA_DRIVER_PATH`,
`CUML_RAPIDS_PREFIX`, `CUML_SOURCE_DIR` (cuML's `cpp/src`, for the shims' inner
loop), `CUML_NATIVE_LIB_PATH`, `RAFT_NATIVE_LIB_PATH`,
`GLMNET_NATIVE_LIB_PATH` (the glmnet oracle's Fortran library) and
`RAFT_SHIM_PROBE` (rkt-raft's probe library, which the memory test reads the
pool through) and `CUML_SHIM_PROBE` (the test-only `libcumlrkt_probe.so`,
installed in the shim's `tests` output, which the model tests load; unset on
a GPU host, they fail rather than skip). `PLTUSERHOME` is
`~/.cache/rkt-cuml-devshell/<hash of the checkout path>/<hash of the rkt-raft,
datasets, nix/racket-tools.nix and glmnet store paths>`. Every install skips what is
already installed, so a bump of any of these pins enters a fresh, empty home. Every shell
entry deletes everything else under this checkout's directory (old pins'
homes), and nothing outside it, so entering a shell with a new pin deletes
the home of a shell still open on the old pin in the same checkout: close
it first, or nest the new shell inside it (a nested shell deletes nothing).
Every entry also deletes the rest of `~/.cache/rkt-cuml-devshell/`, keeping
only the directories of checkouts that still exist (each records its path in
`.checkout`), so the homes of removed worktrees and of older layouts go on
the next entry from any checkout.
If hashing the checkout or the pins fails, the entry warns and deletes
nothing.
The next shell entry copies the new pin's raft tree, links raft from it,
installs raft's docs dependencies (polars, data-frame, datasets,
datasets-core, datasets-r, datasets-uci, datasets-islr, datasets-fetch,
al2-test-runner, rkt-polars' racket-deps) and the tools at
the new revisions, and reinstalls Resyntax. A change of a package's
`info.rkt` or of the shim misses the install stamp inside the same home and
re-runs the install and setup.

### Build memory

The lab host shares 62 GB with other sessions and has OOM'd under parallel
builds. Run nix as `nix … --max-jobs 1 --cores 4`; the flake caps CMake at 4
jobs, nvcc at `--threads=1` and every `raco setup` (and `raco pkg install`
that runs one) at `-j 4`; check `free -g` before a heavy build and
wait below 30 GB available. Never two shim builds at once.

### Gates

native, format, no-syntax-rule, no-raw-malloc, no-noqa, no-twin-copies, no-positional-access, gpu-suite-signals,
gate-constants, layout, pkg-deps, review, compile, test, bindings, sanitizers, gpu, resyntax, docs,
check: `.racket-dev.rktd`
declares their commands for the racket-dev runner
(`racket <plugin>/hooks/gate.rkt . all`), and `push-gates` is the pre-push
subset. The manual's link check (`scripts/check-doc-links.rkt`) runs only
in `docs`, which is not in `push-gates` and runs on CI only on the GPU
runner: run `docs` before any push that touches the scribblings.
`pkg-deps` skips cuml-doc's `racket-doc` and `threading-doc` (`doc_only`:
under `--no-docs` setup cannot see the manual's links), so it never
reports either as unused; drop one by hand when the manual stops linking
into it. It skips cuml-doc's and cuml-test's `datasets` too (`data_only`:
the umbrella brings data that `datasets-core` finds, and no module a package
requires). `bindings` runs the census `scripts/check-bindings.rkt`,
per family (its `families` list): every `cuml_<family>_` export of the staged library is bound once (a
`_job`'s body excepted), every binding is exported, and
`scripts/<family>-bindings.rktd`, keyed by issue, plans each export; a leg
flips its planned entries to due.
`test` and `gpu` run the Racket tests through `scripts/timed-tests.sh`: 180 s a
file on a developer's host, 45 s where `CI` is set and in `nix flake check`, and at the
end one `slow: <seconds> s <file>` line for each file over 45 s. Keep a new
file under 45 s on an idle host.
`forest-model-exhausted-test.rkt` fills the GPU, which fails every other process
on it, so its tests are off in every gate and workflow. Run it by hand, on a GPU
with no other compute process:
`CUML_TEST_EXHAUST_GPU=1 raco test cuml-test/cuml/tests/forest-model-exhausted-test.rkt`.
`sanitizers` builds the `shim-sanitizers` flake check (ASAN and UBSAN; without
a GPU only Abi and Version run, and the GPU suite runs the sanitized gtests
on the device). An LSan leak rooted only in libcuml or libcuda frames goes in
`shim/sanitizers/lsan.supp` with its reason in the commit; never a
libcumlrkt frame. When that file exists, the check's ctest and the GPU
suite's sanitized gtests run with `LSAN_OPTIONS=suppressions=<it>`, and
`gpu-suite-signals` pins that the suite passes it. `.fmt.rkt` uses fmt's internal document model (`fmt/common`,
`fmt/core`), which fmt documents as unstable: re-check `format-fun` and
`format-hash-pairs` when `nix/racket-tools.nix` moves to a new fmt.
`scripts/check-layout.rkt` uses `threading`; `nix/racket-tools.nix` pins
`threading-lib` beside fmt and review, and every Racket home the flake builds
installs it from there first. rkt-polars' `threading-doc` builds against
that pin, so the `layout` check fails unless both `threading-lib` trees
have the same version and the same sources.

`resyntax` (`scripts/resyntax.sh`) runs its tests (`scripts/resyntax-*-test.rkt`)
in CI and when the branch changes `scripts/`, `lint/`, `nix/` or the flake, then
Resyntax with the `cuml-recommendations` suite (the default
recommendations and `cuml-rules`) against the merge base with the PR's base
branch, which it asks `gh` for. `RESYNTAX_BASE=<ref>` names the base
instead, for a stacked branch with no PR yet or no `gh`:
`RESYNTAX_BASE=origin/cluster/kmeans-6 scripts/resyntax.sh`. The analyzer
timeout is `--analyzer-timeout MS` or `RESYNTAX_ANALYZER_TIMEOUT`, 120000 by
default; `--file F` (repeatable) analyses files instead of a diff. Every file
an analyzer timed out or failed on is listed as a warning (an Actions
`::warning`), and the run still passes: the rules that need that analyzer did
not run there, so raise the timeout to cover it.

A file Resyntax skips after an error fails the run, named with the error: no
rule ran on it. Resyntax marks such a skip as a `skipping <file>` line with
nothing after the path, then ` encountered an error during initial analysis`
or `… macro expansion`. A `skipping <file> because …` warning, as for a
`#lang info` file, passes. `scripts/resyntax-skip-test.rkt` pins both;
`plans/upstream-bugs.md` (Tooling) has the known trigger.

Resyntax expands what it reads, so CI's lane runs in the `.#ci` shell. It links
raft and the cuml packages and compiles them without docs or a cuML or raft shim
(`provisionLinted` in `flake.nix`); the skip test checks that a module requiring
`cuml` and `raft` is analysed there. Each shell's provisioning step stamps the
home only when every command in it succeeded. In CI a failed required step exits
the shell: every step of `.#ci`, and the Racket install of the default shell;
the default shell's lint-tool and Resyntax installs are not required there, as
the GPU lane uses neither. rkt-raft is copied to a unique `.partial.*` directory
and moved into place whole; a `.partial.*` copy is deleted only once it is an
hour old, as a younger one may be another shell's.
`checks.provision-linted-stamp` runs the provisioning text both shells ship and
pins the stamps, which steps exit each shell in CI, and the copy.

The pinned Resyntax is branch `fast` of bkc39/resyntax: upstream, with a linear
`identifier-usage-analyzer` (#128) and `--jobs`, `--cache` and `--make`. The gate
compiles the changed files, then analyses `RESYNTAX_JOBS` at a time (default 6,
or fewer cores). Outside CI, a file unchanged since an earlier run is skipped,
through the cache in `~/.cache/resyntax` that every checkout shares. The cache
misses a change to a macro that an unchanged file uses; `RESYNTAX_NO_CACHE=1` or
CI runs without it.
`no-positional-access` (`lint/positional.rkt`) refuses `cadr`, `caddr`, `cadddr`,
`second` through `tenth` and `list-ref` with a literal index under `cuml-test` and
`cuml-glmnet-test`, except a name the file binds itself: read a test table's rows with
`match-define` or `match-lambda`. `lint/tests/positional-access-test.rkt` and
`pattern-oracle-test.rkt` hold the exact cases, and its flake check runs the
script under the flake's racket (`racketGate`).
`no-twin-copies` refuses, under `cuml-test`, a `def host(`, `json.dump(` or `sys.argv[2]` in a `.py`
file other than `python/twin_common.py`, and a quoted `"26.12.00"` or `"1.8.0"` in any file outside
`private/python-env.rkt`; it fails on a root without `cuml-test` and on a file grep cannot read;
`scripts/no-twin-copies-test.rkt` runs it on the fixture tree `scripts/fixtures/no-twin-copies`
and `scripts/no-noqa-test.rkt` runs `no-noqa` on a copy of the checkout's `.rkt` and `.scrbl` files
with `scripts/fixtures/no-noqa` added, and `scripts/timed-tests-test.rkt` runs `timed-tests.sh` on
files that fail, crash, are killed and time out (all three in the `test` gate and the `racket` flake check; an
unreadable-file case prints a `SKIP:` line when the file still reads, as under root).
`no-noqa` and `no-twin-copies` source `scripts/grep-gate.sh`: `hits` (grep, failing on its exit
status 2) and `refuse` (one line per hit whose `file:text` matches none of the anchored regexes
it is given, plus a GitHub `::error` annotation under Actions). The
`racket-review` flake check builds the package build's Racket home
(`installRacketHome`), Resyntax with its catalog dependencies
(`resyntaxSources` in `nix/racket-tools.nix`, at the devshell's
`resyntaxRev`) and the compiled cuml packages before `scripts/review.sh`,
because the copy check expands every compared file's requires. Resyntax does
not visit a module's top level as a body, so `who-pair-to-define/who` fixes
pairs in internal definition contexts and the `review` lint refuses them at
module level.

### Test support

raft has no public test support yet, so the tests import raft internals;
replace each when raft offers a public form:

| Module | Bindings | Used by |
|---|---|---|
| `raft/private/array` | `buffer->device-array`, `device-array-buffer` (a strided view) | `private/scaler-data` |
| `raft/private/resource` | `with-release` | `loader-test`, `device-memory-test`, `private/device-memory`, `private/program`, `private/python-env` |
| `raft/private/foreign/memory` | `buffer-drop-count`, `release-failure-count`, `resources-drop-count` | `model-test` (`release-failure-count`, `resources-drop-count`), `model-memory-test`, `memory-test`, `kmeans-memory-test`, `kmeans-estimator-memory-test`, `dbscan-memory-test`, `linkage-memory-test`, `spectral-memory-test`, `metrics-memory-test`, `standard-scaler-memory-test`, `pca-memory-test`, `tsvd-memory-test`, `linear-model-memory-test`, the `svc-*`, `svr-*` and `svm-*` tests, `private/process-memory`, `forest-model-memory-test` |
| `raft/private/job` | `executor-threads`, `jobs-live` | `model-memory-test`, `memory-test`, `kmeans-memory-test`, `kmeans-estimator-memory-test`, `dbscan-memory-test`, `linkage-memory-test`, `spectral-memory-test`, `metrics-memory-test`, `standard-scaler-memory-test`, `pca-memory-test`, `tsvd-memory-test`, `linear-model-memory-test`, `private/process-memory`, `neighbors-memory-test`, `forest-model-memory-test`, `forest-model-lifetime-test` |
| `raft/tests/private/collect` | `collect-until`, `drain-finalizers!`, `settled-count` | `model-test`, `model-memory-test`, `memory-test`, `kmeans-memory-test`, `kmeans-estimator-memory-test`, `dbscan-memory-test`, `linkage-memory-test`, `spectral-memory-test`, `metrics-memory-test`, `linear-model-memory-test`, `standard-scaler-memory-test`, `standard-scaler-refusal-test`, `pca-memory-test`, `pca-refusal-test`, `tsvd-memory-test`, `tsvd-refusal-test`, `umap-refusal-test`, `tsne-refusal-test`, `spectral-embedding-refusal-test`, `table-refusal-test`, `private/process-memory`, `neighbors-memory-test`, `forest-model-memory-test`, `forest-model-lifetime-test`, `forest-model-exhausted-test`, `forest-model-refusal-test`, `forest-model-predict-refusal-test`, `private/random-forest-refusals` |
| `raft/tests/private/probe` | `probe-pool-used`, `test-pools` (needs `RAFT_SHIM_PROBE`) | `private/process-memory`, `model-memory-test`, `standard-scaler-refusal-test`, `pca-refusal-test`, `tsvd-refusal-test`, `umap-refusal-test`, `tsne-refusal-test`, `spectral-embedding-refusal-test`, `table-refusal-test`, `neighbors-memory-test`, `forest-model-refusal-test`, `forest-model-predict-refusal-test`, `private/random-forest-refusals` |
| `raft/tests/private/deposits` | `filled` | `model-test` |
| `raft/tests/private/gpu` | `test-gpu`, `gpu-skip`, `test-unless-skipped` | `smoke-test`, `device-memory-test`, `docs-test`, `guide-docs-test`, `guide-decomposition-test`, `guide-embeddings-test`, `guide-embeddings-figures-test`, `guide-embeddings-seeds-test`, `guide-embeddings-twin-test`, `guide-plots-test`, `guide-twin-test`, the `kmeans-*`, `dbscan-*`, `linkage-*`, `agglomerative-*`, `spectral-*`, `hdbscan-*`, `table-*`, `metrics-*`, `scores-*`, `silhouette-*`, `trustworthiness-*`, `standard-scaler-*`, `pca-*`, `tsvd-*`, `umap-*`, `tsne-*`, `linear-regression-*`, `ridge-*`, `elastic-net-*`, `logistic-regression-*` and `mbsgd-*` tests, `preprocessing-docs-test`, `linear-model-docs-test`, `linear-model-memory-test`, the `linear-model-glmnet*` and `logistic-regression-glmnet-*` tests, the `linear-model-real-*` tests, `decomposition-docs-test`, `manifold-docs-test`, the `svc-*`, `svr-*` and `svm-*` tests, `private/process-memory`, `private/python-env`, `private/model-probe`, the `neighbors-*` tests |

The repo's own test support, in `cuml-test/cuml/tests/private/`:

| Module | Bindings |
|---|---|
| `cuml-error` | `check-cuml-error kind message-or-regexp thunk`, `raised` |
| `process-memory` | `pool-sample`, `baseline-sample`, `test-process-memory`, `test-rounds-and-refusals` (one fit round, its refusals, the buffers it frees), `test-fit-memory what #:rounds #:sample-every #:setup #:buffers-per-round #:buffers-per-refusal #:mid-fit-buffers` (the linear-model and svc memory tests: `setup` returns one round's thunk and the refusals, made once; rounds, refusals, pool and process flat; each refused call drops exactly `#:buffers-per-refusal` buffers, 0 by default, 1 for svc's encoded class codes, and the calls refused part-way through a fit `#:mid-fit-buffers` more between them, the multiclass svc's first pair's deposit), `device-slack`, ... (the memory tests' sampling) |
| `device-memory` | `process-device-bytes`, `device-free-bytes`, `call-with-device-allocation`, `no-process-memory-reason`, `process-memory-skip` |
| `forest-referee` | Treelite's bytes on the host: `host-forest` (every field of the format by name, so a test can write a malformed one), `host-forest->bytes`, `bytes->host-forest`, `make-host-forest` (from nested `split`s, `category-split`s and leaves), `repeated-forest-bytes`, `with-header`, `with-tree-field` |
| `forest-predict-referee` | a forest's answers in exact rationals, walked on the host: `referee-leaf-ids`, `referee-leaf-values`, `referee-per-tree`, `referee-output-leaves` (the leaves that add up to each output), `referee-average-factor`, `referee-sums` and `referee-transform` (the postprocessor, with a slack for rounding) |
| `forest-sums` | `check-values` (a prediction within the rounding of the referee's sums), `exact-sums?`, `no-slack`, `check-rows=` |
| `forest-answers` | a `forest-model`'s answers as lists: `answers`, `answers-of`, `predicted` (load, answer, release), `model-matrix` (random rows on the device), `forest-dtype`, `forest-features` |
| `forest-data` | the forests: `random-host-forest` (by seed), `random-rows` (an X with NaN, infinities, categories and values on the thresholds), `small-forest`, `binary-forest` (one output for two classes, as boosted forests have), `chain-tree`, `many-class-forest` (nearly all leaf vectors, for the memory laws), `documented-forest` (the manual's `data/forest.tl`) |
| `random-forest-data` | the random forests' fixtures: `problem`, `grid-problem` (columns that tie), `distinct-problem` (a column without ties), `wide-problem` (22 columns), `dyadic-weights`, `real-weights`; `fit-problem` (options as a hash), `fitted-parts` (either result's forest and importances), `grown-of` (a forest's bytes and importances), `result->host-forest` (`#:without` fields of its trees), `check-one-forest`, `repeat-by-counts` and `some-counts` (rows copied by whole weights) |
| `random-forest-referee` | a fitted forest against its training rows: `tree-visits` (the rows at every node), `best-gain` and `visit-gain` in exact rationals (gini) or bigfloats (entropy), `tally` |
| `random-forest-laws` | `test-forest-laws`, the classifier's laws for one dtype; `exhaustive`, the options of a fit that tries every split; `gain-slack`, how far below the best a split's gain may be |
| `random-forest-arguments` | the fit jobs' arguments by name: `argument-names`, `argument-refusals` (one the shim refuses for each), `changed-arguments`, `run-fit-job`, `check-argument-refusals` |
| `random-forest-schedules` | `check-schedules` (one forest whatever the streams, batches and layout), `weightings`, `check-threads` (fits at once against fits in turn) |
| `random-forest-refusals` | what both random forests refuse: `option-rows`, `sample-weight-rows`, `feature-rows`, `fit-changed` (a fit with changes), `check-fit-refusals`, `test-shape-refusals`, `test-predict-refusals`, `check-held-nothing` (a refused fit's memory) |
| `random-forest-regressor-refusals` | those of the regressor over one small problem: `fit-of`, `small-fit`, `check-refusals` |
| `random-forest-regression-data` | the regressor's fixtures: `regression` (features and targets), `grid-regression` (targets in 64ths, whose sums are exact), `real-regression`, `distinct-regression` (distinct whole targets and a column in their order), `criteria`, `fit-regression` |
| `random-forest-regression-referee` | the gain of a split for each criterion, in exact rationals or 160-bit logarithms, with a bound of what the fit's rounding may change: `split-gain`, `threshold-gains` (every split of a node), `side-of` |
| `random-forest-regression-laws` | `test-forest-answers`, `test-forest-gains` and `test-forest-schedules`, the regressor's laws for one dtype |
| `random-forest-twin-data` | the classifier's twins over `python/random_forest_twin.py`: `fixture`, `trial` (a fixture, options that differ from the defaults, weights), `test-option-twins` (every option, for the fixtures named) and `test-weighted-twins` (weights and batches), bit for bit, in files of their own to stay under the 45 s timeout, `test-real-twins` (breast cancer, iris, wine), `python-answers`, `sklearn-answers`, `fitted` (the estimator of a trial), `forest-params`; `shared-options` and `options-of`, which the regressor's twins take too |
| `random-forest-regression-twin-data` | the regressor's twins over the same script, bit for bit: `test-option-twins` (every option by every criterion), `test-weighted-twins`, `test-real-twins` (diabetes), `regression->fixture`, `fitted`, `python-answers`, `check-python` |
| `common-data` | the helpers more than one family's tests use (a host table becomes a device matrix or vector by raft's own `list*->device-matrix` and `list->device-vector`, a blank one by `device-matrix` and `device-vector`, each with `#:dtype`): `host` (a device vector, or a list, as a list), `pick` (the elements at a list of indices), `noise` (the indices labelled -1), `block-starts` (where each block of a list of block sizes starts), `repeat-each`, `kept-rows xs weights` (the elements of nonzero weight), `scaled-rows`, `columns-of`, `squared-distance`, `mean`, `relative`, `worst` (the largest absolute difference of two lists), `unit-roundoff`, `least-magnitude` (a dtype's least subnormal), `on-vector xs [dtype]` (optional host values, `#f` passing through, as a device vector; dtype `'float64` by default), `unscaled`, `flonum-exact`, `gamma` (γ_k = ku/(1 − ku)) and `gaussian`. A helper a second family needs moves here, not into the first family's module |
| `kmeans-data` | the k-means fixtures (the grids, blobs, host conversions, weights) and tolerances (`tolerance`, `close?`, `scaled-close?`); `deviation` and `outcome` (a k-means result as host lists) |
| `dbscan-data` | the DBSCAN fixtures (the hand grid, seeded integer grids, distance matrices, `repeat-rows`, the cosine margin generator), the host oracle `dbscan-oracle`, `canonical`, `same-partition?` and `fitted-lists` (`dbscan-fit` composed with `result->lists`) |
| `linkage-data` | `connectivities`, the single-linkage fixtures (the hand grids, the tie line, `group-rows`, `two-far`), the host oracles (`linkage-oracle`: a Prim minimum spanning tree, the minimax cophenetic matrix, `oracle-bounds` and `oracle-partition` for the cuts), `children->labels`, `children-heights`, `children-cophenetic`, `valid-dendrogram-problems`, `partition-refines?` and `linked-lists` (`single-linkage-fit` composed with `result->lists`) |
| `spectral-data` | the spectral fixtures (`blobs`, `circles`, `moons` in float32, `sparse-blocks`, `cliques`, and the shared `three-blobs`, `three-blobs-matrix` and `three-blocks`), the `fit-case` struct (a named fixture with its truth, k, options and comparison) and its constructor `planted` (options default to none, comparison to `'labels`), the `graph` struct, `unit-path n`, `unit-rings count n`, `unit-rings-of sizes` and `unit-star n` (unit-weight paths, disjoint rings of equal or given sizes, and stars), and its transforms (`knn-graph`, the host kNN connectivity graph; `permute-graph`, `graph-shuffle`, `graph-map-vals`, `graph-edit` with `set-entry`, `graph-upper`, `graph-scale-upper`, `graph-dense`), `graph->vectors` and `edited-vectors` (`graph-edit`, then `graph->vectors`), `planted?`, and `labels` and `graph-labels` (the two fits composed with the labels' host list) |
| `model-probe` | the probe library (`CUML_SHIM_PROBE`) and its jobs: `probe-model` (a native model of `#:kind` with a payload and a region), `probe-touch` (a use, optionally held on a gate), `probe-release`, `probe-counts` (created, released, destroyed, stale), `with-gate`, `await-waiter`, `test-model-probe` (a missing library raises `exn:fail:cuml`, so the tests fail rather than skip) |
| `refusal-rows` | the refusal tables' `row` struct (id, message, call), `check-row name row` (a regexp message matches after the `name: ` prefix), and the squared-norm cases' `with-row` and `norm-message`; the refusal grids `grid dt [n]`, `with-bad-row`, `other` (the other float dtype), `float-most`, `bad-X-rows` and `index-message` |
| `estimator-data` | `apply-options proc options arg ...`: `proc` called with a symbol-keyed hash as keywords; `round-trips constructor changed`: each parameter of `(constructor)` built alone from `changed`, read back; `printed v` (its `~a`, `~s` and `~v` forms); `listed v` (a device vector or matrix as host lists, `#f` as is); `subsets`, `twice`, `keyword-of` and `keywords-of` |
| `hdbscan-data` | the HDBSCAN fixtures (`dataset` by name from `dataset-names`, the seed-0 numpy normals in `normals-0.rktd` behind b50, b10 and one-blob), `fitted-of` and `fit-lists` (a fit as host lists in a `fitted` struct), `same-fit?` and `persistence-close?` (equal but for persistence within 1e-5), and the host oracles `structure-problems` and `descent-problems` |
| `program` | `run-program program`: `program`, a quoted module form, run in a fresh `racket`; returns its exit status, stdout and stderr (used by `program-test`, `dbscan-refusal-test`, `spectral-law-test`, `hdbscan-refusal-test`, `hdbscan-law-test`, `table-test`, `load-test`, `pca-transform-law-test`, `private/umap-determinism-data`, `private/tsne-determinism-data`) |
| `table-data` | `synthetic-table names columns` (a `dataset-table` built by reflection: datasets-core has no public constructor, so this depends on its struct staying `#:transparent`), `numeric-selections` (each of datasets-core's own sets with its all-real columns, as `selection` structs, whatever other dataset packages are installed), `host-rows`, and the edge values `edge-table` (float64) and `edge-table32` |
| `metrics-data` | the metrics fixtures (seeded `labels` and `label-pair`, the `overlap` blobs and their `overlap-labels`, `three-groups`, the tie-free `projection`, `grid-20`), the relabellings (`monotone-maps`, `bijection`), `random-permutation`, and the host oracles `sorted-distinct` and `host-counts`, and `median`; the regression fixtures `regression-pair n #:offset #:noise #:seed #:dtype #:weighted?` (y, y + noise·N(0, 1) and optional U[0, 3) weights, narrowed to the dtype) and `regression-cases` (the 120 seeded R5 cases), `pow2-scaled` (a list or rows times 2^k), and the exact rational oracles `exact-r2`, `exact-mse` and `exact-accuracy`; `r2-gap` and `r2-bound` (R5's relative gap and its 1e-14) |
| `scores-data` | the scores' shared helpers: `on` (a list, rows, or either as a device array), `r2`, `mse` and `accuracy` (each score on lists, with `#:dtype`, `#:pred` or `#:true`, and `#:weight` dtypes), `label-cases #:seed #:count #:most` (seeded int32/int64 label pairs over palettes of edge values) and `integer-weights n seed` (U{0..8} weights, never all zero) |
| `scores-twin-data` | the scores twin's helpers: `checked-twin-results` (`twin-results` over `python/metrics_twin.py`, checked against the metrics family's `libcuml-version`; `metrics-twin-test` uses it too) and `case-of op y p w #:dtype #:pred-dtype` (one case's payload); the twin tests split T1, T2 from T3, T4 to stay under the 45 s file timeout |
| `pca-data` | the PCA fixtures (`fixtures`, each a `fixture` of a name and float64 rows, among them `normal-fixture`, `integer-fixture` and `wide-fixture`; `fixture-rows` and `fixture-matrix` narrow to a dtype, optionally keeping the first rows; `axis-rows`, `tie-rows`, `constant-column`, `duplicate-rows`), `fitted-of` (a result's arrays as host lists in a `fitted` struct), `dot`, `norm`, `column`, `gaps`, `first-max-entries`, `orthonormality-bound` (L4: 4·d·u full, 8·d·u Jacobi), and the host oracles `host-project`, `host-reconstruct` and `host-gram` |
| `pca-twin-data` | the PCA twin's fixture payload (`twin-rows`, at most 40k elements; `twin-key`, `twin-ks`, `twin-case`, `twin-results`), `named` (a fixture by name), `fit-ours` (a fit as an `ours` struct), `l14-problems` (the spec's L14 bounds, the failures as strings), `check-against-sklearn`, one fixture's sklearn twin cases, and `test-against-cuml`, a fixture's cuML twin test by name (the twin tests split by fixture to stay under the 45 s file timeout) |
| `linear-data` | the linear-regression fixtures (`normal-case n d seed #:weighted?`, dyadic normal rows with dyadic weights in [0.5, 2], as an `lcase` of name, X, y and w; `law-cases`, the T-law grid; `rounded-case`, a case narrowed to a dtype and back), `on-matrix`, `lcase-device`, `fitted-of`, `within` (got over bound), `check-law name got bound` (a non-finite bound fails, naming the law), `kappa-of c fi` (κ over the kept columns, those with a nonzero centred diagonal, so a constant column with an intercept is dropped as the shim drops it), `check-law-case name got bound` and `law-case name body ...` (one law in its own test case, named after the enclosing one, so a failing law cannot hide a later one), and the exact oracles `oracle-lstsq` (the min-norm weighted least-squares `solution` in rationals, with κ from `condition`) and `host-cosine` (the residual cosine on the raw data; `#:alpha` for the ridge stationarity), `scaled-case c #:X #:y #:w` (a case with X, y and w times factors), `weighted-spread xs ws` (one column's Σw(x − x̄)²), `floor-log2`, `integer-draws salt count` (seeded integers in [−11, 11]), `wobble i` (the targets' offset (31i mod 17)/16), `lstsq rows y dt algorithm` (a fit read back exactly), `prediction-gap rows y fit` (against the exact least-squares predictions, relative to max\|y\|) and `outcome thunk` (its value, or its error's message) |
| `linear-data` (ridge oracle) | `oracle-ridge` and `ridge-oracles` (the exact rational ridge solution, with κ_α, a certified lower bound on κ₀ over the varying columns, σ²_min, σ²_max and ‖XᵀWy‖ in a `ridge-solution`, over the α grid of `ridge-data`'s `alpha-ratios`), and `ridge-solve` (one from a Gram, the inner `eigen-bracket` pair of its varying columns and its outer pair) |
| `exact-algebra` | `dot`, `integer-scaled` (a list's common denominator and the list times it), `mat*vec` (in integers, scaled by common denominators, when every entry is exact), `min-norm-solve` (fraction-free Bareiss elimination and back-substitution when the matrix is exact and nonsingular, else the rref min-norm solve), `eigen-bracket` (λ_max and λ_min each bracketed to within 2^−9, relative, by exact fraction-free positive-definiteness tests of G − sI, started from the exact Rayleigh quotients of f64 power- and inverse-iteration vectors: the inner pair is a lower bound on κ, the outer pair an upper bound), `kept-gram` (the Gram matrix without its zero-diagonal rows and columns), `varying-inner` (the inner pair over `kept-gram`), `outer-bracket`, `eigen-range`, `eigen-bottom` (the outer pair's λ_min), `bottom-vector` (the f64 inverse-iteration vector the λ_min bracket starts from), `norm2`, `bracket-condition` (√(top/bottom) of a pair, +inf.0 once bottom ≤ 1e-14·top) and `condition` (the outer pair); `inexact-rows`, `float32-of` and `single?`; `map-diagonal f M` and `equilibrated-condition` (a bracket on the condition number of the unit-diagonal scaling of an exact symmetric matrix) |
| `linear-twin-data` | the linear-regression twin's helpers: `case-request op c dt fi settings` (one case's bits payload, `settings` a hash of the op's own keys), `request` and `results` (both for `python/linear_regression_twin.py`), `theirs` (a twin result as a fit), `check-cuml-parity` (each staged fit bitwise, or held to `staged-law`: one column 4uκ·size, float64 with an intercept u·d·(4κ(3 + κ) + 2κ²)·size, L1-e), `check-cuml-failures`, `p1-cases`, `one-column`, `with-constant` |
| `ridge-data` | `alpha-ratios` and `solvers` (the ridge grid), `ridge-case-fit` and `ridge-case-result`, `ridge-result-fit`, `check-ridge-laws` and `check-ridge-fit c fi dt solver fit exact` (R1 to R3 for one fit, each law its own test case; a float32 'auto or 'eig fit where u·κ₀ ≥ 1 is held to R1 at 2^10 rather than 128 and R3 at 2^10 rather than 64, the measured envelopes of L2-k), `lstsq-algorithm` (the L1 algorithm a ridge solver routes to), `widest-spread c fi` (the largest column spread) and `rounding-alpha c dt fi` (u times the smallest: the largest alpha taken as 0) |
| `ridge-twin-data` | the ridge twin's checks over `python/ridge_twin.py`: `check-raw-parity` (Python cuML), `check-sklearn-parity` and `check-staged-parity` |
| `elastic-net-oracle` | `problem-of` (a case's exact weighted Gram, XᵀWy, means and Σw as an `en-problem`), `alpha-max`, `oracle-elastic-net` (host f64 CD for the support, then the exact rational solution on it, certified by its signs and the off-support subgradients, with μ and σ; `#:bottom` takes a known lower bound on λ_min of XᵀWX in place of `eigen-range`'s), `host-kkt` (K, B and A of the shim's stop check, exact up to the square roots) and `s2-bound` (the coefficient-distance bound) |
| `elastic-net-data` | `correlated-case n d corr seed #:weighted?`, the law grid (`l1-ratios`, `alpha-ratios`, `tols`, `selections`, `law-alpha`, `case-alpha`), `dyadic-weight-case` and `mirrored-weight-case` (64 rows of weights 1, 4 and 16, for the weighted twin), `en-case-fit` (a case's fit as an `en-run`, any fit procedure by `#:fit`), `en-fit`, `check-elastic-net-laws`, and for one fit `check-kkt-laws` (`#:relative? #f` drops K ≤ B where float32 rounding can put a relative stop over tol, L3-b) and `check-distance-laws`, `positive-rows-of` (the rows of positive weight), `check-accuracy` (the bound a fit meets, by name), `coef-distance` |
| `linear-laws` | `staging-of` (the `staging` the fit solves in, on the shim's pre-scaled weights: each column's and y's power of two, the weights' power of four, which columns are kept, and κ and the outer bracket's ends of the kept, staged columns, L1-e), `centring-gamma` (γ_h of the device x̄, and of the unweighted ȳ, which has the same count, for a case's row count and weighting), `y-centring-gamma` (γ_(h_y) of the device ȳ: raft's strided G + 3 + s when weighted, coalesced s + 2 otherwise; refused above 2²⁹ rows), `check-oracle-laws` and `check-lstsq-fit` (T1 to T4 for one fit in the fit's staged coordinates, each law its own test case; T1 and T3 carry the centring error, through κ̃′ and the capped C1 and C3, and T4 counts every rounding of the intercept's closed form, both under a `mean-model` (each centre's error and T4's sum bound): the shim's compensated means by default (`shim-means`) or, with `#:means device-means`, cuML's device means' worst case for the row count, L1-e; `#:coef-centring? #f` drops C1 and `#:cap-scale` scales its Sherman–Morrison cap, for the host tests that need them), `check-prediction-law` |
| `linear-centring-data` | the helpers `linear-laws-centring-test`, `linear-laws-centring-arms-test` and `linear-laws-centring-weighted-test` share: the float32 emulations of the shim's means (`medium-kernel-mean`, `strided-weighted-mean`, `serial-mean`), `weighted-mean`, the exact solves of a centred or moved problem (`centred-solve`, `moved-solve`), `failed-laws` (the T-laws a fit fails), `consistent`, `check-host-fit`, the bottom-eigenvector perturbations (`staged-bottom-vector`, `mean-radius`, `worst-y-epsilon`, `sherman-morrison-step`, `offset-grid`, `bottom-grid-fit`), `case-weights`, `case-staging` and `exact-norm` |
| `real-linear-data` | the real-data cases (diabetes, mtcars, wine and breast-cancer from `datasets/core` by response, raw and standardised, unweighted and with seeded integer weights 1 to 4, in each dtype; each a `real-case` of the narrowed `lcase`, its exact `en-problem` and its `eigen-bracket`, made once per process; `real-lcase name arm dt` is one narrowed `lcase` alone; `offset-law-arms` is the offset arms by dtype on which the laws discriminate, every arm in both dtypes since #112, L1-e), and their checks against the exact solve: `check-real-lstsq` (every algorithm), `check-real-ridge` (both solvers over the ridge path), `check-real-elastic-net` (lasso, l1-ratio 0.5 and 0.1 over α_max·10^(−3k/5), and zeros just above α_max), `check-real-score` (each estimator's score against the exact R² of its own predictions, within `r2-bound`) and `check-real-refusal` (l1-ratio 0 at the ridge path's start); `test-real-set name` takes `#:dtypes`, `#:arms` (pairs of raw, standardised or `(offset . k)` (every column plus 2^k) and unweighted or weighted) and `#:checks` (lstsq, ridge, elastic-net and score by default, and refusal), so a slow set splits across files |
| `logistic-data` | the logistic-regression fixtures: `blob-case` (dyadic Gaussian blobs as an `lr-case`), `separable-case`, `with-column`, `scaled-case`, `case-fit`, `setting-fit`, `case-y`; `fit-parts` as an `lr-fit`, `fit-flat`, `coef-flat`, `scaled-parts`, `gauged-fit`, `gauged-case-fit` (a case's gauged float64 fit at the tight tol and max-iter, with `#:C`, `#:sample-weight` and `#:class-weight`), `gauged-sklearn`, `correct`; the shared `setting`s (`default-setting`, `penalty-settings`), `default-tol`, `tight-tol`, `default-tol-cap`, `cutoff-message` and `cutoff-exn?`, `balanced-class-weights ys` (each class's exact n/(k n_c), as a hash), `repeated-rows c counts` (each row repeated its count of times, unweighted) and its inverse on labels, `collapsed labels counts` (one label per row of nonzero count) |
| `neighbors-data` | the nearest-neighbors fixtures: `ncase`, `referee-cases` (3 shapes × 4 kinds × 2 seeds), `case-rows`, the row makers (`uniform-rows`, `offset-rows`, `clustered-rows`, `grid-rows`, `integer-rows`, `dyadic-rows`, `haversine-rows`, `simplex-rows`, and `offset-clustered-rows`, σ 1e-3 around 8 N(0,1) centres plus an offset, U-N24's cases), `seeded`, `usable` (drops the rows cosine or correlation refuses), and `search`/`searched` (fit then search, on the device or as host lists) | the `neighbors-*` tests |
| `neighbors-oracle` | the exact referee: `exact-terms` (each pair's selection value and ε: rationals, integers for integral rows, the transcendental metrics in double from exact sums with a 2⁻⁴⁵ allowance), `check-rows` (R0–R3, and S2 with `#:self`), `check-referee`, `ratio-of`, `worst-ratios` (printed with `NEIGHBORS_RATIOS`), `tie-equal?`, `u`, `γ` (γₖ at float32) and `η` (2⁻¹⁴⁹) | the `neighbors-*` tests |
| `neighbors-laws` | S, Z, Y, T, P and N, and the digits checks (`check-digits-integer`, `check-digits-self`, `check-digits-self-all`) | the `neighbors-*` law tests |
| `neighbors-determinism-data` | D: the configurations, run in this process and in fresh ones (`run-program`) | `neighbors-determinism-test` |
| `neighbors-twin-data` | the twins over `python/neighbors_twin.py`: `twin`, `twin-configs`, `check-cuml-twins` (TC), `check-sklearn-twins` (TS, R1–R3 on sklearn's distances; `#:graph` takes sklearn's distance graph and ours), `check-cuml-graph-twins` (G3), `neighbors-twin-params` | `neighbors-twin-test`, `neighbors-twin-sklearn-test`, `neighbors-real-digits-twin-test`, `neighbors-real-digits-sklearn-test`, `neighbors-graph-twin-test` |
| `neighbors-radius-oracle` | the radius graph's exact float32 referee (`radius-referee`, `check-radius-referee`), `radius-searched` (fit then radius graph), `graph-lists`, `radius-rows`, `subset?` | the `neighbors-radius-*` tests, `neighbors-twin-data`, `neighbors-determinism-data` |
| `neighbors-radius-referee` | RG1's cases, `check-referee-columns` (one d per file) | `neighbors-radius-referee-{1d,2d,3d}-test` |
| `neighbors-graph-data` | `graph-parts` (a CSR's indptr, indices and data as host lists), `graph-rows` (a flat list cut into rows of k), `stepped-indptr` (0, k, …, mk) | `neighbors-graph-test`, `neighbors-graph-twin-test`, `nearest-neighbors-estimator-test`, `neighbors-twin-data` |
| `neighbors-digits` | `digits` (the 1797 digits rows as float64 host lists) and `queries` (every ninth row) | the `neighbors-real-digits-*` tests, `neighbors-ivf-recall-digits-test` |
| `neighbors-recall` | A5: `recall` (recall@10 against exact float64 distances, a hit within 1e-6 relative of the k-th), `exact-distances`, `configs` (the four IVF settings d, f, p, q), `bars`, `check-recall-bars` (3 builds per setting, each at least its bar) | the `neighbors-ivf-recall-*` tests |
| `neighbors-calls` | `call-search` and `keyword-call` (a refusal row's keywords applied in order), `refused`, `searches`, `search-prefix`, `index-of` (a result's index) | `neighbors-refusal-test`, `neighbors-ivf-refusal-test`, `neighbors-radius-refusal-test` |
| `svm-data` | the svc and svr fixtures: `svm-case` (name, X, y, w, C, kernel, dtype, gamma, source; an svc case), `svr-case name X y kernel dtype #:w #:C #:gamma #:epsilon #:source` (an `svm-case` with an epsilon), `gram-source` (points, kernel, gamma, degree, coef0: the rows a `'precomputed` case's matrix came from), `gram-rows source rows` (k(row, pⱼ) in double flonums, one list per row; `on-matrix` rounds once), `gram-case`, `native-case` (the linear case on a linear source's rows; any other source kernel is a match error, since `svm-case` carries no degree or coef0), `with-weights`, `precomputed-cases`, `svr-precomputed-cases` and `precomputed-weighted-cases` (the grid's rows as linear, poly, rbf and sigmoid matrices), `svm-fit` (an svr fit's `n-support` a one-element list), `dyadic-blobs n d seed #:sep #:flip`, `dyadic-multiclass-blobs n d k seed #:sep` (k centres, labels 0..k−1), `dyadic-regression n d seed`, `fresh-rows`, `kernels`, `kkt-cases` and `weighted-cases` (the svc law grid), `svr-kkt-cases` and `svr-weighted-cases` (the svr grid, ε ∈ {0, 1/10, 1/2}), `alternating-weights n` (1, 2, 1, …), `fit-tol` (the fits' and K's tol, 1e-3), `case-fit` (svr-fit for an `svr-case`, else svc-fit), `result->svm-fit` and `decisions` (either result, by its type), `label-encodings` (name, classes, device dtype or `#f`), `encoded-labels`, and `check-refused prefix thunk` (an `exn:fail:cuml` whose message starts with the prefix; the svc and svr refusal tests) |
| `svm-twin-data` | the svc and svr twins: `twin` (script, fit, targets, settings, outputs, sklearn-bounds; `svc-twin` here, `svr-twin` in `svr-twin-data`), `fixture` (name, rows, labels), `twin-fixtures` (dyadic blobs 300×4 and 2000×10), `breast-cancer` (standardised), `separable-blobs` (sep 8, no flips), `twin-gammas`, `trial` (fixture, dtype, kernel, gamma), `trial-fit`, `twin-request family op trial gamma #:settings`, `twin-answers`, `fitted-trials`, `check-cuml-twins family trials` (T1 bitwise; T2 for `'scale`: Python's γ is 1/(d·its `X.var()`), and ours is within `one-rounding?` of it), `sklearn-trials fixture dtype` (linear, poly and rbf at `'scale`), `check-sklearn-twins trials #:separable?` (S1, S2 and train accuracy; S3: labels equal and the support sets differ only on the margin), `differs-only-on? on? ours theirs column ...` (the support sets differ only at rows where `on?` holds; S3 and the svr tube law), `precomputed-trials fixture dtype` (its linear and rbf γ ¼ matrices as `gram-fixture`s, γ sent as 0.25; S-bounds keyed by the source kernel through `sklearn-bound`), `twin-params family #:unbound`, `multiclass-trial` (a `trial` with a shape), and `gamma-bits`, `gram-gamma`, `result->hash` and `scale-gamma` for `svm-multiclass-twin`; the twin tests split by dtype to stay under the 45 s file timeout |
| `svm-precomputed` | the `'precomputed` laws shared by the svc and svr files: `check-gram-exact` (G0: every dot product's Σ\|xᵢₖzₖ\| on the 2⁻¹² grid below 2¹², by `exact-dot?`), `check-linear-identity` (G1/G2 against `native-case`), `check-shape-laws case who` (H1-H5), `check-determinism` (D1, D2), and the refusal fixtures `linear-gram`, `gram-asymmetric`, `gram-scaled`, `gram-noisy` (K + ½N(0,1)) |
| `svm-multiclass` | the multiclass svc laws: `law-blobs` (k = 3 120×3, k = 5 150×3), `problems-of` and `pair-rows` (the OvO and OvR problems and their rows of X), `subset-case`, `check-subfits dt #:part #:of` (M3: every estimator bitwise the binary fit on its rows, k {3, 5} × 4 kernels × both shapes × no weights, weights, a hash, both), `check-gram-pairs` (kernel 4 against linear on the same rows), `check-referees` and `ovr-decision-referee` (the vote from an independent pair enumeration), `first-argmax`, `folded`, `multipliers-of`, `law-hash` and `balanced-rationals` (the class-weight fold and `'balanced` in exact rationals) |
| `svm-multiclass-twin` | the multiclass twins: `multiclass-fixtures` (k = 3 300×4, k = 10 2000×10), `multiclass-trials dt kernels` (both shapes; kernel 4 only with linear), `check-multiclass-twins` (M8: decision, predict, support, intercept and n-iter bitwise against Python cuML's estimators; `'scale` by T2 per estimator), `check-sklearn-multiclass kernel #:bounds #:class-weights #:least` (M9, M15: label agreement and decision bounds where the votes agree), `check-class-weight-twins dt` (M10, M14: the binary fold against Python's) |
| `svr-oracle` | the exact ε-SVR oracle over `svm-oracle`'s kernels and bounds: `check-svr-law dt epsilon` and `check-svr-weighted-kkt dt` (through `check-cases`), `half-span ys [tol]` ((max − min − tol)/2), `initial-gap` and `span-epsilon` (Z's first SMO gap in the dtype over the targets, and an ε that many ulps from making it tol) |
| `svr-twin-data` | the svr twin over `python/svr_twin.py`: `svr-twin`, `twin-epsilon`, `svr-twin-fixtures` (dyadic regression 300×4 and 2000×10), `diabetes-fixture` (X and y standardised), `check-svr-sklearn-twins` (S1, S2 the tube law), `check-svr-twins dt kernels` (T1 and T2 over both fixtures and `twin-gammas`; the svr twin files split poly from the rest, to stay under the 45 s file timeout) |
| `svm-oracle` | the exact svc and svr oracle: `exact-kernel` (rational for linear and poly, 192-bit bigfloat for rbf and sigmoid), `kkt-of` and `check-kkt` (K1-K7 for either case, over the dual's variables: one per row for svc, α̂ = dual⁺ and α̂* = dual⁻ per row for svr; K1 duals nonnegative for svc only, since svr's are by construction and the box carries its K1; K6 strictly ascending support, K7 every support vector X's row in the dtype), `exact-decision`, `decision-bound`, `decision-ratio` (for a `'precomputed` fit, x is a kernel row and the kernel error is 0); the Gram branch of `kkt-of` (gᵢ = Σⱼ dualⱼ·G[i][sⱼ] over the rounded matrix; K7 is `sv` #f); `narrow`, `narrowed` (a list), `rounded` and `stepped dt v k` (k ulps of the dtype); and the svc and svr case loops: `cases-of cases #:dtypes #:kernels #:epsilon #:sources`, `check-cases cases check` (a test case per case; fails on an empty selection), `check-referee cases kernels #:dtypes` (R1), `check-weighted-kkt`, and `test-gpu-part title #:part i #:of k` (a `test-gpu` over every k-th case from the i-th, titled "title, part i of k", so a file stays under the 45 s file timeout; i > k is refused at expansion) |
| `logistic-twin-data` | `logistic-twin op c dt #:penalty #:C ...` (an `lr-case`'s payload for `python/logistic_regression_twin.py`), `setting-twin`, `logistic-twin-results`, `their-fit`; `twin-trial`, a twin test's row |
| `logistic-sklearn-twin` | `optimum-gap-bound dt` (a tight fit's gap to sklearn's optimum), `sklearn-trials cases settings #:dtypes` `check-sklearn-twins rows #:repeated?` and `check-weighted-sklearn-twins dt` (the weighted multiclass cases under the penalised settings, repeated): each fit at the tight tol within T3 of sklearn's optimum, at the default tol within its cap, predicting sklearn's labels off the boundary; `#:repeated? #t` gives sklearn the integer-weighted case's repeated rows (its saga does not converge under sample weights) and adds the gap of our fit of those rows to T3 (#124) |
| `logistic-twin-rows` | the split twin files' shared grid: `rows` (dtype × case × penalty × fit-intercept), `request`, `for-each-twin proc trials #:request` (one Python batch, then `proc` on each trial and its answer), `row-fit`, `row-name`, `repeatable?`, `classes-of`, `float32-binary-bound` |
| `logistic-oracle` | `residual-of X y w coef intercept #:penalty #:C #:l1-ratio #:fit-intercept #:tol #:dtype`: the check's residual, objective and bound recomputed in bigfloats from a returned point (without an intercept, each column's residual divided by the smaller of its centred and RMS spreads, as the shim's, once the centred spread is resolved in `dtype`), `case-residual c parts s #:tol #:fit-intercept #:dtype` (the oracle residual of an `lr-case`'s fitted parts under a `setting`, the one the logistic tests share) |
| `logistic-newton` | `newton-coef X y #:lam #:fit-intercept`: the unweighted binary optimum of the mean log-loss plus `lam`/2 times the squared coefficients (the intercept unpenalised), by undamped Newton in float64 from zero (at most 100 steps), for the coefficient gap of a fit |
| `mbsgd-data` | the MBSGD fixtures: `normal-rows`, `tiled-rows` (distinct rows cycled, for large repeat cases), `reg-target`, `blob-rows` (two Gaussian blobs and their 0/1 labels, by minority share), `with-ones`; `reg-parts` and `clf-parts` (a result as coef list and intercept), `coef-gap`; the grids `penalties`, `learning-rates`, `dtype-penalties` |
| `mbsgd-gate-data` | the `mbsgd-gate-*` tests' shared fixtures and checks: `grid-rows` and `grid-targets` (300×5 normal rows), `blobs` and `labels` (512×6 blobs), `rose eta0` (the objective-rose refusal's regexp), `check-classifier-rise loss` and `check-classifier-lower loss` (the blobs classifier at α 10, batch 1, refused at eta0 0.05 and passing at 0.01); the gate test is split across those files to keep each under the GPU suite's 45 s `--timeout` |
| `mbsgd-twin-data` | `reg-fit`, `clf-fit`, `clf-result` (a fit at Python cuML's defaults overridden by a keyword hash), `overridden base more` (one keyword hash over another), `twin-request op dt X settings #:y #:codes #:loss #:seed` (a payload for `python/mbsgd_twin.py`), `mbsgd-twin-results`, `their-parts` |
| `sgd-replay` | `sgd-replay X y #:loss ... #:n-iter-no-change`: the `sgdFit` schedule (minibatches, learning rates, penalties, the stop rule) on host floats without shuffling, returning a `replay` of coef, intercept, epochs run and the smallest relative margin of any stop test |
| `real-mbsgd-data` | `diabetes #:standardise?`, `check-diabetes-twin`, `check-diabetes-gap` (the objective gap to the exact ridge optimum at alpha 1e-4), `check-breast-cancer dt` (train accuracy of the documented arms) |
| `real-logistic-data` | `labelled-set name response excluded #:standardise?` (a `datasets/core` set as a `labelled`; nothing is loaded at require time), `stationary-bound`, `residual-at r X y #:penalty #:fit-intercept` (a result's, over host rows), `check-stationary`, `check-sklearn-optimum`, `check-raw-refusal` (the refusal, and Python cuML's point off the optimum), `check-raw-rescued set capped refused` (capped arms within a cap of the pinned optimum or, where the cap is `#f`, within the check's own residual bound; refused arms by the cutoff), `check-raw-optima` (each pinned optimum stationary), `raw-optima-settings` and `raw-optima-path` (`raw-logistic-optima.rktd`, written by `racket private/raw-logistic-optima.rkt`), `check-score`; float32 l2 takes the second-smallest gap of 5 fits |
| `raw-breast-cancer` | `raw-breast-cancer`: the unstandardised breast-cancer set as a `labelled`, loaded when this module is required, so only the files that use it require it |
| `elastic-net-twin-data` | the elastic-net twin's checks over `python/elastic_net_twin.py`: `check-raw-parity` (Python cuML, bit for bit) and `check-sklearn-parity` (scikit-learn, within sklearn-distance) |
| `linear-refusal-rows` | the refusal rows linear-regression and ridge share: `shared-fit-rows go`, and `grid`, `targets`, `with-cell`, `with-element`, `overflow-X`, `overflow-y` |
| `tsvd-data` | the truncated SVD fixtures (`normal-fixture`, `offset-fixture`, `duplicate-fixture`, `wide-fixture`, `zeros-fixture`, `twos-fixture`, `tie-fixture`, `law-fixtures`, `normal-rows-of`, and `householder-fixtures` with known spectra, each an `exact`), `tsvd-of` (a result's arrays as host lists in an `svd` struct), `exact-reference` (the float64 SVD's `reference`), `accuracy-problems` (L8's bounds, the failures as strings), `sign-matched` (a reference with each component's sign matched to a fit's, for the tie fixture), and the host oracles `host-transform`, `popvars` and `squared-norm` |
| `tsvd-twin-data` | the truncated SVD twin's cases (`twin-cases`, each a `twin-case` of at most 40k elements; `twin-results`, one Python run for a list of ops), `theirs-svd` and `theirs-reference` (a twin result as an `svd` or a `reference`), and `ours` (our fit, transform and inverse of a case) |
| `scaler-data` | the standard-scaler fixtures (`normal-rows`, `generated-rows`, `dyadic-rows`, `constant-rows`, `rows-of` (a flat list in rows of a width), `strided-vector`), `ulp`, `bits-equal?`, `float32-roundoff` (the float32 unit roundoff), `vector-shape` and `matrix-shape`, `round-to`, `standardisation-errors`, and the host oracles `host-transform` and `host-inverse` (float32 emulated with `flsingle`); `statistics` |
| `umap-data` | the UMAP fixtures (each a `fixture` of a name, float64 rows and labels: `blobs`, `far-blobs`, `overlap`, `tiny`, and the interleaved split `held-out-fit` / `held-out-new`), `digits` (sklearn's digits from the twin; twin tests only), `tail-split` (a fixture's first 80% and last 20%) and `jittered fixture seed` (each entry plus a uniform draw below 0.01, so neighbour distances do not tie), `fixture-X` (float32 matrix), `fixture-y` (int32 labels), `relabel`, `finite-rows?`, `twin-case fixture result` (a Python cuML case for `python/umap_twin.py`, from a fit's parameters and curve), `ours fixture new options` (an `outcome` of the fit, its embedding and the transform of `new`, with `options` a symbol-keyed hash through `apply-options`), `case-of` and `check-parity fit new configs [#:transform?]` (L6: each config's fit, and transform unless `#f`, bitwise equal to Python cuML's), `check-quality init fits held new` (L7: each fit's and the held-out transform's trustworthiness within Python cuML's 20-seed spread), and `check-within name ours spread` (that spread check, shared with `tsne-data`) |
| `umap-determinism-data` | L5's quoted program over `umap-data`'s fixtures: `narrow-configs metrics` (`far-blobs`, both inits, n-components 2, 3 and 16, with and without y), `wide-configs init` (600 components on `held-out-fit`, 30 epochs) `digest` (a matrix's float32 SHA-1, required by the quoted programs) and `check-repeatable configs [#:program]` (3 runs in one process, then 2 more processes; used by the five `umap-determinism-*test`s and, with its own program, by `tsne-determinism-data`) |
| `tsne-determinism-data` | L4's quoted program over `umap-data`'s `far-blobs` and `digits`: `check-tsne-repeatable name metrics` (both inits; embedding digest, KL and n-iter equal in and across processes) |
| `tsne-data` | `wide-blobs` (12000×50, five centres), `check-small-sweep method init` (L3: n = 2 to 40, finite or the divergence refusal), `embedded`, `derived-neighbours`, `tsne-case fixture result` (a case for `python/tsne_twin.py`), `check-tsne-parity fixture configs` (L5, L13: bitwise embedding, KL and n-iter against Python cuML) and `check-quality method fixtures` (L6: trustworthiness within Python cuML's 20-seed spread) and `check-sklearn fixtures` (L6: exact within 0.05 of sklearn's exact t-SNE) |
| `spectral-embedding-data` | `stochastic-blocks sizes p-in p-out seed [#:weighted?]` (a seeded planted-block `graph`, symmetric and sorted, and its truth), `stochastic-graph` (its graph at 0.3/0.01), `heavy-pair exponent [#:graph] [#:between]` (a graph plus one pair at 2^exponent), `polygons count m` (count identical regular m-gons 1000 apart, as rows), `quantised`, `rows-matrix`, `embedded` (a result's embedding as host rows), `embedded-graph g [options]` (`-fit-graph` on a `graph`, options through `apply-options`), `sign-ruled?`, `eigen-residuals g rows [#:norm-laplacian]` (per column, the shim's B3-y residual computed on the host) and `residual-bound`, `column-gaps` (per column, max \|E − S\| / max \|S\|), `cosine-gaps`, `embedding-case` and `graph-case` (cases for `python/spectral_embedding_twin.py`), `embedding-checks` and `graph-checks` (L5 entries: a label, a case and a bitwise check against Python cuML), `check-twins entries` (every entry in one Python run), and `twin` |
| `spectral-embedding-determinism-data` | L4's quoted program over `blobs`, `digits`, `sbm` and `three-blocks`: `dense-configs name` (10 and 256 neighbours, drop-first × norm-laplacian), `graph-configs name` and `check-spectral-embedding-repeatable configs` (`check-repeatable` with that program) |
| `spectral-embedding-twin-data` | `parity-configs [n-neighbors]`: n-components 2 and 8 × drop-first × norm-laplacian, shared by the L5 twin tests |
| `manifold-refusal-data` | the refusal inputs UMAP and t-SNE share: `tiny-with cells` (`tiny` with cells replaced), `nan-row`, `large-row`, `zero-row`, their messages `nan-message`, `large-message`, `cosine-message`, and `listed-X` (a host list, for the view check); `tiny-X` and `least-rate-message` |
| `blob-data` | `uniform-source seed` (a seeded uniform [0, 1) thunk on its own generator), `normal-source seed` (a seeded Box–Muller standard-normal thunk over it) and `centred-blobs centres per-group seed` (float32 Gaussian rows around each centre, and their group labels) |
| `guide-data` | `evaluated-chapter name` (a guide example chapter's `examples` forms evaluated in order in a `make-cuml-eval` sandbox that shares `cuml`, `pict` and `raft` with the test; returns the evaluator and each block's values; `#:through name` stops after the block that defines `name`), `chapter-file path ...` (a file under the guide's collection directory), `embeddings-pin key` (the Embeddings chapter's pinned values, one table that its printed blocks and its prose are checked against), `example-blocks` (the forms of each `examples` block of a read document), `read-document` (a `.scrbl` file read as a datum), `flattened-text` (a file's text with each whitespace run one space), `check-scored ids labels columns text` (a clustering's sorted table, its ARI against `table-ari`, both rounded to `text`), `misplaced-by-class` (per class, the labels that differ from the renumbered classes) and `mismatches` (their sum), `drawable-label?` (a label id the figures' palette draws, or noise), the figure pixels (`pixels`, optionally a top-left region; `blended`, a palette colour at the plots' alpha; `close-to?`, `painted`, `drawn?`; `noise-shade?`, a pixel of the noise grey over white at half coverage or more, which the noise checks count against the same plot without noise), `scaled-matrix` (a dataset's columns standardized on the device), `table-ari` (the exact rational adjusted Rand index of a host table), `cluster-columns` (a contingency table's columns, sorted, so a renumbering moves no pin), `host` (a device vector's first n values), `boundary-margin` (a number's distance to the nearest rounding boundary at some places); the guide's own `class-ids`, `counts-of` and `rounded` come from `guide/helpers.rkt` |
| `python-env` | `run-twin script input` (in.json to out.json), `test-twin` (probes `import cuml` on first use, not at load), `test-python` (skips without `python3` and numpy; a GPU is not needed), `twin-params theirs #:unbound` (a twin's parameters under Racket names, without `verbose`, `output-type` and `#:unbound`, `'()` by default), `twin-results script requests #:expected-cuml #:expected-sklearn #:fixtures #:run` (one run of a twin written by `python/twin_common.py`'s `run`, by `#:run`, `run-twin` by default; checks its `version.cuml` against `python-cuml-version`, the pinned Python cuML release, and against `#:expected-cuml`, a family's `libcuml-version`, when given, and its `version.sklearn` against `#:expected-sklearn` when that is a string; `#f`, the default, skips it; the scaler, pca, guide and guide-embeddings twins pin it; the other families are #159; `checked-results` is the check alone), `twin-default-params script #:unbound #:expected-cuml #:expected-sklearn #:run` (the `"params"` op's result, checked as `twin-results` checks it, through `twin-params`; `#:unbound` defaults to `'()`); `floats->bits dt xs` and `bits->floats dt bits` (reals to, and flonums from, their IEEE bits, 4 bytes for `float32`, else 8; `real->floating-point-bytes` takes an exact real as it is) and `matrix->bits dt rows` (rows flattened, then `floats->bits`), the payload builders of the linear, logistic and mbsgd twins; `python-sklearn-version`, the pinned scikit-learn release, which the scaler, pca, guide and guide-embeddings twins pass as `#:expected-sklearn`; `or-null`. Every twin `twin-results` reads runs under `test-twin`, which needs `import cuml`, so `version.cuml` stays required and `twin_common.versions` probes `ImportError` only (a broken cuML still fails) |

cuml-glmnet-test's, in `cuml-glmnet-test/cuml/tests/private/` (its tests
require cuml-test's modules by collection path):

| Module | Bindings |
|---|---|
| `glmnet-data` | glmnet (bkc39/glmnet, coordinate descent on R glmnet's Fortran, a test-only flake input) as an oracle at `#:standardize? #f`: `glmnet-binomial` and `glmnet-multinomial` (an `lr-case` and a `setting` at λ = 1/(C·W), α the l1 share: 0 for l2, 1 for l1; thresh 1e-20, 1e-18 for the multinomial, which on iris l1 at C 1 converges no tighter), `glmnet-gaussian c alpha l1-ratio` (λ = alpha·r + s·alpha·(1 − r), α = alpha·r/λ, s the weighted population sd of y, centred with an intercept: glmnet divides the whole penalty by s, so its ridge part is off by s otherwise; cuML's ridge alpha is this alpha times W; thresh 1e-26, within 1e-12 of the exact optimum on the `law-cases`); glmnet takes no weights, so integer weights are replicated rows, and `whole-weighted` scales a case's dyadic weights by 64 to integers; `narrowed-lr-case` rounds an `lr-case`'s rows to a dtype (`rounded-case` does an `lcase`); `trial c #:Cs #:float32 #:float64 #:default` (a case, its C grid, the tight-tol gap bound per dtype, `bound-of`, and `#f` or a procedure from a dtype to the default-tol fit's bound, `default-bound`), `trial-case`, `trial-Cs` |
| `gaussian-glmnet-data` | `check-gaussian` (per setting, lasso, elastic-net and ridge: float64 against `glmnet-gaussian`, float32 against `glmnet-gaussian` on the float32-rounded rows, each within its trial's bound, and the default-tol fit within `default-bound`), `law-trials shapes` (the `law-cases` draws of those shapes and the weighted draws with their weights scaled by `whole-weighted`, weighted only up to 1000 rows) |
| `logistic-glmnet-data` | `check-binomial` and `check-multinomial`: per setting, the float64 fit against glmnet's and the float32 fit against the float64 one, each within its trial's bound; multinomial coefficients uncentred and intercepts centred, and the probabilities |

`hyperparameters-test` and `estimator-support-test` define their own tables
(`widget-params`, `gadget-params`) and estimators to test the macros apart
from k-means; `hyperparameters-doc-test` reads the `defproc`s of
`reference/{clustering,spectral,hdbscan,preprocessing,decomposition,manifold,estimators}.scrbl` and checks them against
the tables.

Every SKIP line the GPU suite allows matches one ERE in
`scripts/allowed-skips.txt`; a new kind of SKIP is red until a line there
names it, and `device-memory-test` pins that the MIG line matches and the
no-GPU and no-twin lines do not.

The Python twins run with `LD_LIBRARY_PATH` set to the dev shell's driver
farm only, so no host CUDA library shadows the ones the wheels were patched
against. `import cuml` is probed from the temp directory with
`PYTHONSAFEPATH`: `python3 -c` puts the working directory on `sys.path`,
where a same-named directory would shadow the wheel and answer yes with
nothing installed.

The memory test measures this process's device memory through NVML
(`nvmlDeviceGetComputeRunningProcesses_v3` for the CUDA device's UUID,
filtered by pid), not `cuMemGetInfo`, which counts every process on the GPU.
NVML reports it at once, in 2 MiB pages, with about 262 MiB of context;
the blobs loop grows it by one 32 MiB step, hence the 128 MiB slack.
Where NVML lists no device for the CUDA UUID (a MIG instance), both memory
tests SKIP. The device-memory test's holder process sets
`PR_SET_PDEATHSIG`, so it dies with the test even when `raco test --timeout`
kills the test outright.

## Documentation

- One manual, `cuml-doc/cuml/scribblings/cuml.scrbl`. It assumes a catalog
  install, shows Racket code only, and says nothing of Nix, shims, the ABI,
  legs, future work or Python.
- The landing page: what the library binds, then the bold License,
  Acknowledgements and AI Disclosure paragraphs, the install line, the table
  of contents. No empty chapters.
- Two parts, after glmnet's: the guide (`guide.scrbl`, `guide/`: Getting
  started, Concepts with every `deftech` and the hyperparameter rule in
  `concepts-parameters`, and one `ex-*` chapter per
  algorithm or family on real data from the `datasets` umbrella) and the reference
  (`reference.scrbl`, `reference/`: the entries, on small synthetic data).
  `datasets-core` is a dependency of cuml-lib; the `datasets` umbrella a
  build-dep of cuml-doc and cuml-test, named in Getting started's install
  line and the Examples intro.
- The guide's helpers are one module, `guide/helpers.rkt`: Getting started
  shows its `require`, Examples its definitions, every guide sandbox
  evaluates both (`utils.rkt` reads them from the file), and the guide
  tests require the module, so a helper a chapter uses is never copied
  into a test.
- The guide's figures are picts from those helpers (`plot/no-gui`'s
  `plot-pict`), drawn live by the examples: no committed images.
  `guide-plots-test.rkt` pins the colours by label id, the sizes, and every
  count a figure's prose names; `guide-twin-test.rkt` checks the
  Decomposition chapter's printed values against an sklearn twin, and
  `guide-embeddings-twin-test.rkt` the Embeddings chapter's against Python
  cuML.
- Every exported name gets a Scribble entry with live examples
  (`scribble/example`, never pasted output), each pinned in
  `cuml-test/cuml/tests/docs-test.rkt` (the reference;
  `preprocessing-docs-test.rkt` for `reference/preprocessing.scrbl`,
  `decomposition-docs-test.rkt` for PCA in `reference/decomposition.scrbl`
  and `reference/pca-estimator.scrbl`, `tsvd-docs-test.rkt` for its
  truncated SVD section and `reference/truncated-svd-estimator.scrbl`,
  `manifold-docs-test.rkt` for `reference/manifold.scrbl`,
  `ensemble-docs-test.rkt` for `reference/ensemble.scrbl`, whose
  `data/forest.tl` it also pins to the referee's writer) or
  `guide-docs-test.rkt` (the guide; `guide-datasets-test.rkt` for its
  data's citations and install line; `guide-decomposition-test.rkt` for the
  Decomposition chapter's k-means, `guide-embeddings-test.rkt` for the
  Embeddings chapter's scores and `guide-embeddings-figures-test.rkt` for
  its figures, which evaluate the chapter's own
  examples in order in a sandbox (`evaluated-chapter`) and pin their
  printed scores, as `guide-plots-test.rkt` does for its figure).

## CI

`.github/workflows/nix.yml` (lint, `nix flake check`, Resyntax) and
`gpu.yml` (the GPU suite and the manual on the self-hosted runner, gated on
`vars.GPU_RUNNER`), with the GitHub Actions nix cache; actionlint checks them
in `format`. No GPU runner is registered (#1), so the GPU suite runs locally:
before a PR merges, run the `gpu` gate on a GPU host and give its result in
the PR.
