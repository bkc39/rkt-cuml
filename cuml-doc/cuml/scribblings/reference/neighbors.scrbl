#lang scribble/manual
@(require scribble/example
          (for-label cuml
                     racket/base
                     racket/contract/base
                     raft))

@(define ev (make-base-eval #:lang 'racket/base '(require cuml raft)))
@(define int32-count @racket[(integer-in 1 2147483647)])
@(define metrics
   @racket[(or/c 'euclidean 'sqeuclidean 'manhattan 'chebyshev 'minkowski 'canberra
                 'cosine 'correlation 'inner-product 'haversine 'jensenshannon)])
@(define p-range @racket[(or/c +inf.0 (and/c rational? (>=/c 1) (<=/c 3.4028234663852886e+38)))])

@title[#:tag "neighbors"]{Nearest neighbours}

@defmodule[cuml/neighbors #:no-declare]
@declare-exporting[cuml/neighbors cuml]

@examples[#:eval ev #:hidden
(define X (list*->device-matrix '((0.0 0.0) (1.0 0.0) (0.0 2.0) (5.0 5.0) (6.0 5.0) (5.0 7.0))
                                #:dtype 'float64))
(define Q (list*->device-matrix '((0.0 0.5) (5.0 5.5)) #:dtype 'float64))
]

@defstruct*[nearest-neighbors-result ([X device-matrix?]
                                      [n-samples-fit exact-positive-integer?]
                                      [n-features-in exact-positive-integer?]
                                      [n-neighbors exact-positive-integer?]
                                      [effective-metric symbol?]
                                      [effective-p (or/c #f flonum?)]
                                      [fit-method symbol?]
                                      [index #f])]{
A fitted exact search: a float32 copy of the rows, the default neighbour count, and the metric it
searches by. @racket['minkowski] at p 1, 2 or @racket[+inf.0] searches as @racket['manhattan],
@racket['euclidean] or @racket['chebyshev], and @racket[effective-p] is then @racket[#f].}

@defproc[(nearest-neighbors-fit [X device-matrix?]
                                [#:n-neighbors n-neighbors #,int32-count 5]
                                [#:algorithm algorithm (or/c 'auto 'brute) 'auto]
                                [#:metric metric #,metrics 'euclidean]
                                [#:p p #,p-range 2]
                                [#:params params (or/c #f hash?) #f]
                                [#:resources resources device-resources? (current-device-resources)])
         nearest-neighbors-result?]{
Keeps a float32 copy of X for exact search. Search is in float32: float64 values are rounded to
the nearest float32, and distances are float32. @racket['euclidean] and @racket['cosine] use
‖x‖² + ‖y‖² − 2x·y, which loses precision for points much closer together than to the origin;
centre X first. @racket['inner-product] ranks by largest inner product. @racket['haversine] takes
two columns, latitude and longitude in radians. @racket['jensenshannon] takes nonnegative rows and
does not normalise them. @racket[p] is used by @racket['minkowski] only. Rows are refused when not
finite, when a squared norm exceeds 2¹²⁵, when the metric is undefined on them (a zero row under
cosine, a negative entry under Jensen–Shannon, and under correlation a row whose centred squared
norm is below 4γ@subscript{d+2} times its squared norm, γ@subscript{k} = ku/(1 − ku), u = 2⁻²⁴), and
under @racket['minkowski] at p above 2 when the sum of |x − y|^p can overflow float32. A float64 X
is checked again once rounded to float32, and a float64 query's Minkowski bound uses its rounded
values.
scikit-learn's default metric is @racket['minkowski] (the same distances at p 2), it accepts p
above 0, and it computes in float64.
@examples[#:eval ev #:label #f
(define nn (nearest-neighbors-fit X #:n-neighbors 2))
(nearest-neighbors-result-effective-metric (nearest-neighbors-fit X #:metric 'minkowski #:p 1))
(eval:error (nearest-neighbors-fit X #:metric 'l2))
]}

@defproc[(nearest-neighbors-kneighbors [result nearest-neighbors-result?]
                                       [X (or/c #f device-matrix?) #f]
                                       [#:n-neighbors n-neighbors (or/c #f #,int32-count) #f]
                                       [#:resources resources device-resources? (current-device-resources)])
         (values device-matrix? device-matrix?)]{
The k nearest fitted rows to each row of X: an m×k float32 matrix of distances, nearest first,
and an m×k int64 matrix of their row indices. Without X it searches the fitted rows, leaving out
each row itself (a duplicate of it is still a neighbour), so k is at most n − 1. Rows at equal
distance come in no fixed order, and which of them take the last places can differ between runs;
the distances repeat exactly. A distance is never NaN. A result changed after fit is refused as
fit would refuse it, and so is one whose @racket[X] is not a float32 matrix of
@racket[n-samples-fit] by @racket[n-features-in].
@examples[#:eval ev #:label #f
(define-values (D I) (nearest-neighbors-kneighbors nn Q))
(device-matrix->list* I)
(define-values (D₀ I₀) (nearest-neighbors-kneighbors nn #:n-neighbors 1))
(device-matrix->list* I₀)
(eval:error (nearest-neighbors-kneighbors nn #:n-neighbors 6))
]}

@defproc[(nearest-neighbors-kneighbors-graph
          [result nearest-neighbors-result?]
          [X (or/c #f device-matrix?) #f]
          [#:n-neighbors n-neighbors (or/c #f #,int32-count) #f]
          [#:mode mode (or/c 'connectivity 'distance) 'connectivity]
          [#:resources resources device-resources? (current-device-resources)])
         device-csr-matrix?]{
The k-nearest-neighbour graph as a @racket[device-csr-matrix], m×n, or n×n without X. Row i holds
k entries, nearest first (indices unsorted), and self is excluded without X. Under
@racket['distance] the data are kneighbors' distances, else 1.0; a distance of 0 is stored. Data are
float32, indices and indptr int32. It refuses what @racket[nearest-neighbors-kneighbors] refuses,
under its own name.
@examples[#:eval ev #:label #f
(device-csr-matrix->list* (nearest-neighbors-kneighbors-graph nn Q))
(device-csr-matrix->list* (nearest-neighbors-kneighbors-graph nn Q #:mode 'distance))
(eval:error (nearest-neighbors-kneighbors-graph nn Q #:mode 'weights))
]}

@defproc[(nearest-neighbors-params [base (or/c #f hash?) #f]
                                   [#:n-neighbors n-neighbors #,int32-count 5]
                                   [#:algorithm algorithm (or/c 'auto 'brute) 'auto]
                                   [#:metric metric #,metrics 'euclidean]
                                   [#:p p #,p-range 2])
         (and/c hash? hash-eq? immutable?)]{
The hyperparameters of @racket[nearest-neighbors-fit] and @racket[nearest-neighbors], as
@racket[kmeans-params].}

@section[#:tag "nearest-neighbors-estimator"]{Nearest-neighbors estimator}

@declare-exporting[cuml]

@defproc[(nearest-neighbors [params (or/c #f hash?) #f]
                            [#:n-neighbors n-neighbors #,int32-count 5]
                            [#:algorithm algorithm (or/c 'auto 'brute) 'auto]
                            [#:metric metric #,metrics 'euclidean]
                            [#:p p #,p-range 2]
                            [#:resources resources (or/c #f device-resources?) #f])
         nearest-neighbors?]{
The estimator: @racket[fit] (y ignored, no sample weight), @racket[kneighbors] and
@racket[kneighbors-graph].
@examples[#:eval ev #:label #f
(define-values (D* I*) (kneighbors (fit (nearest-neighbors #:n-neighbors 2) X) Q))
(device-matrix->list* I*)
]}

@defproc[(nearest-neighbors? [v any/c]) boolean?]{
Whether @racket[v] is a nearest-neighbors estimator.}

@defproc[(nearest-neighbors-model [estimator nearest-neighbors?])
         (or/c #f nearest-neighbors-result?)]{
The @racket[nearest-neighbors-result] of the fit that made @racket[estimator], or @racket[#f].}

@(close-eval ev)
