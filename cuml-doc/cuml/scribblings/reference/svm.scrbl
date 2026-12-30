#lang scribble/manual
@(require scribble/example
          (for-label cuml
                     racket/base
                     racket/contract/base
                     raft))

@(define ev (make-base-eval #:lang 'racket/base '(require cuml raft)))
@(define int32-count @racket[(integer-in 1 2147483647)])
@(define int32-natural @racket[(integer-in 0 2147483647)])

@title[#:tag "svm"]{Support vector machines}

@defmodule[cuml/svm #:no-declare]
@declare-exporting[cuml/svm cuml]

@examples[#:eval ev #:hidden
(define X (list*->device-matrix '((0.0 0.0) (0.0 1.0) (1.0 0.0) (3.0 3.0) (3.0 4.0) (4.0 3.0))
                                #:dtype 'float64))
(define y '(a a a b b b))
(define X3 (list*->device-matrix '((0.0 0.0) (0.0 1.0) (1.0 0.0) (1.0 1.0) (4.0 0.0) (5.0 0.0)
                                   (0.0 4.0) (1.0 4.0) (0.0 5.0))
                                 #:dtype 'float64))
(define y3 '(a a a a b b c c c))
]

@defstruct*[svc-result ([support-vectors (or/c #f device-matrix?)]
                        [support device-vector?]
                        [dual-coef device-matrix?]
                        [intercept device-vector?]
                        [n-support (list/c exact-nonnegative-integer? exact-nonnegative-integer?)]
                        [classes list?]
                        [label-kind any/c]
                        [n-iter exact-nonnegative-integer?]
                        [kernel symbol?]
                        [degree exact-nonnegative-integer?]
                        [gamma (or/c #f flonum?)]
                        [coef0 flonum?]
                        [cache-size flonum?]
                        [n-features-in exact-positive-integer?])]{
A fitted binary C-SVC: the rows of X with nonzero dual coefficient, in row order; their indices;
y·α, positive for the second class; the intercept; and the count of support vectors in each class.
@racket[gamma] is the value the fit used, and @racket[n-features-in] the columns of X the fit saw,
which predict requires. With @racket['precomputed] there are no support vectors and no γ, so both
are @racket[#f]. Unlike Python cuML's total, @racket[n-support] counts each class, as
scikit-learn's does. @racket[label-kind] is opaque, as
@racket[logistic-regression-result]'s; the constructor refuses classes that are not its labels.}

@defstruct*[svc-multiclass-result ([estimators (listof svc-result?)]
                                   [classes list?]
                                   [label-kind any/c]
                                   [decision-function-shape (or/c 'ovo 'ovr)]
                                   [class-weight (listof flonum?)]
                                   [n-features-in exact-positive-integer?])]{
A fitted C-SVC of three or more classes: its binary fits, in order — every pair of classes i < j
for @racket['ovo], every class against the others for @racket['ovr] — each an @racket[svc-result]
whose classes are 0 and 1, 1 being the pair's second class or the class against the rest, its
@racket[support] rows of X; and each class's weight multiplier (1.0 without
@racket[class-weight]). Python cuML's @tt{support_}, @tt{intercept_} and @tt{n_iter_} are the
estimators' concatenated in this order; like Python cuML it has no @tt{dual_coef_} or
@tt{n_support_} of its own. The constructor refuses a field outside its contract, fewer than three
classes or classes that are not labels of @racket[label-kind], a number of estimators other than
the shape's, or class weights not one per class.}

@defproc[(svc-fit [X device-matrix?]
                  [y (or/c device-vector? list?)]
                  [#:sample-weight sample-weight (or/c #f device-vector?) #f]
                  [#:kernel kernel (or/c 'linear 'poly 'rbf 'sigmoid 'precomputed) 'rbf]
                  [#:degree degree #,int32-natural 3]
                  [#:gamma gamma (or/c 'scale 'auto (and/c rational? (>=/c 0))) 'scale]
                  [#:coef0 coef0 rational? 0.0]
                  [#:C C (and/c rational? positive?) 1.0]
                  [#:tol tol (and/c rational? positive?) 1e-3]
                  [#:cache-size cache-size (and/c rational? positive?) 1024.0]
                  [#:max-iter max-iter (or/c #f #,int32-count) #f]
                  [#:nochange-steps nochange-steps #,int32-natural 1000]
                  [#:decision-function-shape shape (or/c 'ovo 'ovr) 'ovo]
                  [#:class-weight class-weight (or/c #f 'balanced hash?) #f]
                  [#:params params (or/c #f hash?) #f]
                  [#:resources resources device-resources? (current-device-resources)])
         (or/c svc-result? svc-multiclass-result?)]{
Solves the C-SVC dual by SMO: minimise ½αᵀQα − Σα subject to 0 ≤ αᵢ ≤ C·wᵢ and Σyᵢαᵢ = 0,
Qᵢⱼ = yᵢyⱼk(xᵢ, xⱼ), until the largest violating pair is within @racket[tol]. @racket[y] holds
two or more classes: integral numbers on the device, or a list of reals, strings or symbols.
@racket['scale] is 1/(d·Var X) over every element, @racket['auto] 1/d; @racket['sigmoid] is
tanh(γ⟨x, x′⟩ + coef0), @racket['poly] (γ⟨x, x′⟩ + coef0)^degree. @racket[max-iter] bounds the
pair updates (@racket[#f]: none). X is used as given: kernel SVMs are not scale-invariant, so
standardise it. @racket[cache-size] (MiB) is the kernel cache; the fit allocates all of it on the
device, so the default takes 1 GiB. A smaller cache can take another path to another fit within
@racket[tol]. A cache whose index overflows int32 for X's rows is refused, naming the largest that
fits. @racket[C], @racket[tol] and a numeric @racket[gamma] are refused unless their flonums, and for
a float32 X their float32 values, are finite and positive (@racket[gamma]: at least 0);
@racket[coef0] likewise must be finite, and so must a @racket['scale] γ in X's dtype. A fit may not
reach a very small @racket[tol]: on float32 data at 1e-8, one of 300 rows raised, asking for a larger
@racket[tol], and one of 2000 returned short of it, after @racket[nochange-steps] steps without
progress. A row
whose penalty C·wᵢ overflows X's dtype is refused. The
sigmoid kernel is not positive semidefinite, so its fit is one stationary point among several.
The fit repeats bitwise.
@examples[#:eval ev #:label #f
(define r (svc-fit X y #:kernel 'linear))
(svc-result-n-support r)
(device-vector->list (svc-result-support r))
(eval:error (svc-fit X '(a a a a a a)))
(eval:error (svc-fit X y #:gamma -1.0))
]

With @racket['precomputed], X is the n×n kernel matrix, entry (i, j) being k(xᵢ, xⱼ): it must be
square, finite and symmetric, and it is refused when max|Kᵢⱼ|·ΣC·wᵢ can overflow X's dtype.
@racket[degree], @racket[gamma] and @racket[coef0] are checked but unused. Predict then takes, for
each new point, its kernel row against the n training points. @racket[tol] is absolute, so a matrix
far from order 1 may never converge; scale it. A matrix that is not positive semidefinite gives one
stationary point among several, as @racket['sigmoid] does. On rows whose Gram X·Xᵀ is exact in the
dtype, @racket['precomputed] with that Gram is the @racket['linear] fit, bit for bit.
@examples[#:eval ev #:hidden
(define rows '((0.0 0.0) (0.0 1.0) (1.0 0.0) (3.0 3.0) (3.0 4.0) (4.0 3.0)))
(define (gram as bs)
  (list*->device-matrix (for/list ([a (in-list as)])
                          (for/list ([b (in-list bs)])
                            (for/sum ([x (in-list a)] [z (in-list b)]) (* x z))))
                        #:dtype 'float64))
]
@examples[#:eval ev #:label #f
(define p (svc-fit (gram rows rows) y #:kernel 'precomputed))
(device-vector->list (svc-result-support p))
(svc-result-support-vectors p)
(svc-predict p (gram '((0.5 0.5) (3.5 3.5)) rows))
(eval:error (svc-fit (gram rows '((0.0 0.0) (1.0 1.0))) y #:kernel 'precomputed))
]

With two classes the result is the binary fit above, whatever @racket[decision-function-shape].
With k ≥ 3 it is an @racket[svc-multiclass-result] of k(k−1)/2 (@racket['ovo]) or k
(@racket['ovr]) binary fits, each the fit above on its rows, fitted one after another.
@racket['scale] γ is each binary fit's own, as Python cuML's; scikit-learn's SVC computes one over
X. A @racket['precomputed] @racket['ovo] fit reads each pair's rows and columns of the matrix
(Python cuML 26.12 refuses it). @racket[class-weight] multiplies each row's weight by its class's,
each rounded to X's dtype. @racket['balanced] gives class c n/(k·n_c), n_c its rows whatever their
weights, as scikit-learn's @tt{compute_class_weight}. A hash gives its classes their values and the
rest 1, and is refused when it misses a class and names a label that is none. Either is refused
when a class's weight, or C times it, rounds to 0. The weights are
the whole fit's in every binary fit, as in scikit-learn's SVC and Python cuML 26.12.
@examples[#:eval ev #:label #f
(define m (svc-fit X3 y3 #:kernel 'linear))
(length (svc-multiclass-result-estimators m))
(svc-predict m X3)
(shape (svc-decision-function m X3))
(svc-multiclass-result-class-weight (svc-fit X3 y3 #:kernel 'linear #:class-weight 'balanced))
(eval:error (svc-fit X3 y3 #:class-weight (hash 'a 0)))
]}

@defproc[(svc-decision-function [result (or/c svc-result? svc-multiclass-result?)]
                                [X device-matrix?]
                                [#:resources resources device-resources? (current-device-resources)])
         (or/c device-vector? device-matrix?)]{
Σᵢ dual-coefᵢ·k(svᵢ, x) + intercept for each row, in the fit's dtype. The result's
@racket[cache-size] only batches the rows here, so it need only be positive and finite in that dtype.
X is refused when one batch's kernel tile, its rows by the support vectors, overflows an int index,
naming how many rows to predict on at a time. The result is refused when its intercept is not
finite or can overflow the dtype once added to the kernel sum. With a @racket['precomputed] fit, X holds kernel rows
against the training points, one column per training row.

With an @racket[svc-multiclass-result], an n×k matrix, column c for class c: for @racket['ovo]
the votes of the pairs (the second class where the pair's decision is at least 0, else the first)
plus their summed decisions s mapped to s/(3(|s| + 1)), in float64, as scikit-learn's
@tt{OneVsOneClassifier}; for @racket['ovr] each class's binary decision in the fit's dtype.
@examples[#:eval ev #:label #f
(device-vector->list (svc-decision-function r X))
(svc-decision-function m (list*->device-matrix '((0.5 0.5)) #:dtype 'float64))
]}

@defproc[(svc-predict [result (or/c svc-result? svc-multiclass-result?)]
                      [X device-matrix?]
                      [#:resources resources device-resources? (current-device-resources)])
         (or/c device-vector? list?)]{
The second class where the decision function is at least 0, else the first, as @racket[y] was
given. With an @racket[svc-multiclass-result], the class of the largest column, the first on a tie.
@examples[#:eval ev #:label #f
(svc-predict r X)
]}

@defproc[(svc-params [base (or/c #f hash?) #f]
                     [#:kernel kernel (or/c 'linear 'poly 'rbf 'sigmoid 'precomputed) 'rbf]
                     [#:degree degree #,int32-natural 3]
                     [#:gamma gamma (or/c 'scale 'auto (and/c rational? (>=/c 0))) 'scale]
                     [#:coef0 coef0 rational? 0.0]
                     [#:C C (and/c rational? positive?) 1.0]
                     [#:tol tol (and/c rational? positive?) 1e-3]
                     [#:cache-size cache-size (and/c rational? positive?) 1024.0]
                     [#:max-iter max-iter (or/c #f #,int32-count) #f]
                     [#:nochange-steps nochange-steps #,int32-natural 1000]
                     [#:decision-function-shape shape (or/c 'ovo 'ovr) 'ovo]
                     [#:class-weight class-weight (or/c #f 'balanced hash?) #f])
         (and/c hash? hash-eq? immutable?)]{
The hyperparameters of @racket[svc-fit] and @racket[svc], as @racket[kmeans-params].}

@section[#:tag "svr"]{Epsilon-SVR}

@examples[#:eval ev #:hidden
(define Xr (list*->device-matrix '((1.0) (2.0) (3.0) (4.0) (5.0)) #:dtype 'float32))
(define yr (list->device-vector '(1.1 4.0 5.0 3.9 1.0) #:dtype 'float32))
]

@defstruct*[svr-result ([support-vectors (or/c #f device-matrix?)]
                        [support device-vector?]
                        [dual-coef device-matrix?]
                        [intercept device-vector?]
                        [n-support exact-positive-integer?]
                        [n-iter exact-nonnegative-integer?]
                        [kernel symbol?]
                        [degree exact-nonnegative-integer?]
                        [gamma (or/c #f flonum?)]
                        [coef0 flonum?]
                        [cache-size flonum?]
                        [n-features-in exact-positive-integer?])]{
A fitted ε-SVR: the rows of X with nonzero dual coefficient, in row order; their indices;
α − α*, positive where y lies above the tube; the intercept; their count; and the solver's
pair updates. @racket[gamma] is the value the fit used, and @racket[n-features-in] the columns of X
the fit saw, which predict requires. With @racket['precomputed] there are no support vectors and no
γ, so both are @racket[#f].}

@defproc[(svr-fit [X device-matrix?]
                  [y device-vector?]
                  [#:sample-weight sample-weight (or/c #f device-vector?) #f]
                  [#:kernel kernel (or/c 'linear 'poly 'rbf 'sigmoid 'precomputed) 'rbf]
                  [#:degree degree #,int32-natural 3]
                  [#:gamma gamma (or/c 'scale 'auto (and/c rational? (>=/c 0))) 'scale]
                  [#:coef0 coef0 rational? 0.0]
                  [#:C C (and/c rational? positive?) 1.0]
                  [#:tol tol (and/c rational? positive?) 1e-3]
                  [#:epsilon epsilon (and/c rational? (>=/c 0)) 0.1]
                  [#:cache-size cache-size (and/c rational? positive?) 1024.0]
                  [#:max-iter max-iter (or/c #f #,int32-count) #f]
                  [#:nochange-steps nochange-steps #,int32-natural 1000]
                  [#:params params (or/c #f hash?) #f]
                  [#:resources resources device-resources? (current-device-resources)])
         svr-result?]{
Solves the ε-SVR dual by SMO: minimise ½(α − α*)ᵀK(α − α*) + ε·Σ(αᵢ + α*ᵢ) − Σyᵢ(αᵢ − α*ᵢ)
subject to 0 ≤ αᵢ, α*ᵢ ≤ C·wᵢ and Σ(αᵢ − α*ᵢ) = 0, until the largest violating pair is within
@racket[tol]. @racket[y] is a device-vector of X's dtype. Kernels, @racket[gamma], the cache
and the refusals of @racket[C], @racket[tol], @racket[gamma] and the weights are as for
@racket[svc-fit]; @racket[epsilon] must be finite and at least 0 in X's dtype, and a y whose
|yᵢ| + ε can overflow it is refused. When the targets of positive weight span less than
2·ε + @racket[tol] the fit would have no support vectors, so it is refused; lower
@racket[epsilon]. Scaling y, @racket[epsilon], @racket[C] and @racket[tol] by a power of two
scales the fit exactly. scikit-learn's @racket[cache-size] default is 200. The fit repeats bitwise.
@racket['precomputed] takes the n×n kernel matrix as for @racket[svc-fit].
@examples[#:eval ev #:label #f
(define s (svr-fit Xr yr #:C 10.0))
(svr-result-n-support s)
(device-vector->list (svr-predict s Xr))
(eval:error (svr-fit Xr yr #:epsilon -0.1))
(eval:error (svr-fit Xr (list->device-vector '(2.0 2.0 2.0 2.0 2.0) #:dtype 'float32)))
]}

@defproc[(svr-predict [result svr-result?]
                      [X device-matrix?]
                      [#:resources resources device-resources? (current-device-resources)])
         device-vector?]{
Σᵢ dual-coefᵢ·k(svᵢ, x) + intercept for each row, in the fit's dtype; batching and its refusals,
the intercept's refusal and the kernel rows of a @racket['precomputed] fit as for @racket[svc-decision-function].}

@defproc[(svr-params [base (or/c #f hash?) #f]
                     [#:kernel kernel (or/c 'linear 'poly 'rbf 'sigmoid 'precomputed) 'rbf]
                     [#:degree degree #,int32-natural 3]
                     [#:gamma gamma (or/c 'scale 'auto (and/c rational? (>=/c 0))) 'scale]
                     [#:coef0 coef0 rational? 0.0]
                     [#:C C (and/c rational? positive?) 1.0]
                     [#:tol tol (and/c rational? positive?) 1e-3]
                     [#:epsilon epsilon (and/c rational? (>=/c 0)) 0.1]
                     [#:cache-size cache-size (and/c rational? positive?) 1024.0]
                     [#:max-iter max-iter (or/c #f #,int32-count) #f]
                     [#:nochange-steps nochange-steps #,int32-natural 1000])
         (and/c hash? hash-eq? immutable?)]{
The hyperparameters of @racket[svr-fit] and @racket[svr], as @racket[kmeans-params].}

@section[#:tag "svc-estimator"]{SVC estimator}

@declare-exporting[cuml]

@defproc[(svc [params (or/c #f hash?) #f]
              [#:kernel kernel (or/c 'linear 'poly 'rbf 'sigmoid 'precomputed) 'rbf]
              [#:degree degree #,int32-natural 3]
              [#:gamma gamma (or/c 'scale 'auto (and/c rational? (>=/c 0))) 'scale]
              [#:coef0 coef0 rational? 0.0]
              [#:C C (and/c rational? positive?) 1.0]
              [#:tol tol (and/c rational? positive?) 1e-3]
              [#:cache-size cache-size (and/c rational? positive?) 1024.0]
              [#:max-iter max-iter (or/c #f #,int32-count) #f]
              [#:nochange-steps nochange-steps #,int32-natural 1000]
              [#:decision-function-shape shape (or/c 'ovo 'ovr) 'ovo]
              [#:class-weight class-weight (or/c #f 'balanced hash?) #f]
              [#:resources resources (or/c #f device-resources?) #f])
         svc?]{
The estimator: @racket[fit] is @racket[svc-fit] with @racket[#:sample-weight] and needs
@racket[y]; @racket[predict] and @racket[decision-function] are the @racket[svc-] functions; and
@racket[score] is the weighted @racket[accuracy-score], labels outside @racket[classes] counting
as wrong.
@examples[#:eval ev #:label #f
(score (fit (svc #:kernel 'linear) X y) X y)
]}

@defproc[(svc? [v any/c]) boolean?]{Whether @racket[v] is an svc estimator.}

@defproc[(svc-model [estimator svc?]) (or/c #f svc-result? svc-multiclass-result?)]{
The result of the fit that made @racket[estimator], or @racket[#f].}

@section[#:tag "svr-estimator"]{SVR estimator}

@declare-exporting[cuml]

@defproc[(svr [params (or/c #f hash?) #f]
              [#:kernel kernel (or/c 'linear 'poly 'rbf 'sigmoid 'precomputed) 'rbf]
              [#:degree degree #,int32-natural 3]
              [#:gamma gamma (or/c 'scale 'auto (and/c rational? (>=/c 0))) 'scale]
              [#:coef0 coef0 rational? 0.0]
              [#:C C (and/c rational? positive?) 1.0]
              [#:tol tol (and/c rational? positive?) 1e-3]
              [#:epsilon epsilon (and/c rational? (>=/c 0)) 0.1]
              [#:cache-size cache-size (and/c rational? positive?) 1024.0]
              [#:max-iter max-iter (or/c #f #,int32-count) #f]
              [#:nochange-steps nochange-steps #,int32-natural 1000]
              [#:resources resources (or/c #f device-resources?) #f])
         svr?]{
The estimator: @racket[fit] is @racket[svr-fit] with @racket[#:sample-weight] and needs
@racket[y]; @racket[predict] is @racket[svr-predict]; @racket[score] is the weighted
@racket[r2-score].
@examples[#:eval ev #:label #f
(score (fit (svr #:C 10.0) Xr yr) Xr yr)
]}

@defproc[(svr? [v any/c]) boolean?]{Whether @racket[v] is an svr estimator.}

@defproc[(svr-model [estimator svr?]) (or/c #f svr-result?)]{
The @racket[svr-result] of the fit that made @racket[estimator], or @racket[#f].}

@(close-eval ev)
