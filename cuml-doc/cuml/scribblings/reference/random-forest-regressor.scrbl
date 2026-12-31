#lang scribble/manual
@(require scribble/example
          (for-label cuml
                     cuml/ensemble
                     racket/base
                     racket/contract/base
                     raft))

@(define ev (make-base-eval #:lang 'racket/base '(require cuml raft)))
@(define int32-count @racket[(integer-in 1 2147483647)])
@(define share @racket[(and/c (>/c 0) (<=/c 1))])

@title[#:tag "random-forest-regressor"]{Random forest regression}

@declare-exporting[cuml/ensemble cuml]

@defproc[(random-forest-regressor-fit
          [X device-matrix?]
          [y device-vector?]
          [#:sample-weight sample-weight (or/c #f device-vector?) #f]
          [#:n-estimators n-estimators #,int32-count 100]
          [#:split-criterion split-criterion
                             (or/c 'mse 'poisson 'gamma 'inverse-gaussian)
                             'mse]
          [#:max-depth max-depth (or/c #f #,int32-count) #f]
          [#:max-leaf-nodes max-leaf-nodes (or/c #f (integer-in 2 2147483647)) #f]
          [#:max-features max-features
                          (or/c 'sqrt 'log2 #f #,int32-count #,share)
                          1.0]
          [#:n-bins n-bins (integer-in 1 1024) 128]
          [#:min-samples-leaf min-samples-leaf (or/c #,int32-count #,share) 1]
          [#:min-samples-split min-samples-split
                               (or/c (integer-in 2 2147483647) #,share)
                               2]
          [#:min-impurity-decrease min-impurity-decrease (and/c rational? (>=/c 0)) 0.0]
          [#:bootstrap bootstrap boolean? #t]
          [#:max-samples max-samples #,share 1.0]
          [#:random-state random-state (or/c #f (integer-in 0 18446744073709551615)) 0]
          [#:n-streams n-streams #,int32-count 4]
          [#:max-batch-size max-batch-size #,int32-count 4096]
          [#:params params (or/c #f hash?) #f]
          [#:resources resources device-resources? (current-device-resources)])
         random-forest-regressor-result?]{

Fits decision trees as @racket[random-forest-classifier-fit] does, to one finite
target of @racket[X]'s dtype for each row. A leaf predicts the weighted mean of
its rows. The default @racket[max-features] is a fraction, all of the columns;
an exact @racket[1] is one column.

A split lowers the variance with @racket['mse], or half the mean deviance of a
Poisson, gamma or inverse Gaussian target. Poisson targets are not negative, and
the other two are positive.

@examples[#:eval ev #:label #f
(define Xt (list*->device-matrix '((0 0) (0 1) (1 0) (5 5) (5 6) (6 5)) #:dtype 'float32))
(define yr (list->device-vector '(1 1 2 7 8 9) #:dtype 'float32))
(define g (random-forest-regressor-fit Xt yr #:n-estimators 10 #:bootstrap #f))
(random-forest-regressor-predict g Xt)
(eval:error (random-forest-regressor-fit Xt (list->device-vector '(0 1 2 7 8 9) #:dtype 'float32)
                                         #:split-criterion 'gamma))
]

Rounding hides the differences of targets that vary little beside their size.
Where their standard deviation is less than about a sixteenth of their mean in
@racket['float32], or 3e-6 of it in @racket['float64], @racket['mse] fits them
less their median, and adds it back to the leaves: there its forests differ from
those of Python's cuML, which fits the targets as they are. The other criteria
refuse targets that vary less still. Targets too large or too small for their
dtype are refused too.

In @racket['float32], a few groups of targets far apart can still hide the
differences within a group, and no error tells:

@itemlist[
@item{with a tenth or more of the targets far from the rest, @racket['poisson],
@racket['gamma] and @racket['inverse-gaussian] may not fit the rest at all: use
@racket['mse] or @racket['float64];}
@item{with more than half of the targets far from the others, @racket['mse] may
not either: use @racket['float64].}]

The same @racket[random-state] gives the same forest when the sums of the
targets are exact, as they are for whole numbers. Otherwise the GPU adds them in
an order that varies: a @racket['float64] forest differs from run to run, in its
last digits and sometimes in its splits, and a @racket['float32] one rarely
does. Rounding the targets to a multiple of a power of two makes it repeat.}

@defproc[(random-forest-regressor-params
          [base (or/c #f hash?) #f]
          [#:n-estimators n-estimators #,int32-count 100]
          [#:split-criterion split-criterion
                             (or/c 'mse 'poisson 'gamma 'inverse-gaussian)
                             'mse]
          [#:max-depth max-depth (or/c #f #,int32-count) #f]
          [#:max-leaf-nodes max-leaf-nodes (or/c #f (integer-in 2 2147483647)) #f]
          [#:max-features max-features
                          (or/c 'sqrt 'log2 #f #,int32-count #,share)
                          1.0]
          [#:n-bins n-bins (integer-in 1 1024) 128]
          [#:min-samples-leaf min-samples-leaf (or/c #,int32-count #,share) 1]
          [#:min-samples-split min-samples-split
                               (or/c (integer-in 2 2147483647) #,share)
                               2]
          [#:min-impurity-decrease min-impurity-decrease (and/c rational? (>=/c 0)) 0.0]
          [#:bootstrap bootstrap boolean? #t]
          [#:max-samples max-samples #,share 1.0]
          [#:random-state random-state (or/c #f (integer-in 0 18446744073709551615)) 0]
          [#:n-streams n-streams #,int32-count 4]
          [#:max-batch-size max-batch-size #,int32-count 4096])
         (and/c hash? hash-eq? immutable?)]{
The hyperparameters of @racket[random-forest-regressor-fit] and
@racket[random-forest-regressor], as @racket[kmeans-params].}

@defstruct*[random-forest-regressor-result ([forest forest-model?]
                                            [feature-importances device-vector?]
                                            [oob-score (or/c #f flonum?)]
                                            [oob-prediction (or/c #f device-vector?)])]{

A fitted regressor: its @tech{forest model}, of one output, and each column's
importance, as in @racket[random-forest-classifier-result]. The last two fields
are @racket[#f] in the result of a fit. Release @racket[forest] with
@racket[with-native-models]; predictions then refuse the result.

@examples[#:eval ev #:label #f
(device-vector->list (random-forest-regressor-result-feature-importances g))
]}

@defproc[(random-forest-regressor-predict
          [result random-forest-regressor-result?]
          [X device-matrix?]
          [#:resources resources device-resources? (current-device-resources)])
         device-vector?]{

The mean over the trees of each row's leaf. @racket[X] is finite, row-major and
of the fit's dtype and columns.

@examples[#:eval ev #:label #f
(random-forest-regressor-predict g (list*->device-matrix '((0 0) (9 9)) #:dtype 'float32))
]}

@section[#:tag "random-forest-regressor-estimator"]{Random forest regressor estimator}

@declare-exporting[cuml]

@defproc[(random-forest-regressor
          [params (or/c #f hash?) #f]
          [#:n-estimators n-estimators #,int32-count 100]
          [#:split-criterion split-criterion
                             (or/c 'mse 'poisson 'gamma 'inverse-gaussian)
                             'mse]
          [#:max-depth max-depth (or/c #f #,int32-count) #f]
          [#:max-leaf-nodes max-leaf-nodes (or/c #f (integer-in 2 2147483647)) #f]
          [#:max-features max-features
                          (or/c 'sqrt 'log2 #f #,int32-count #,share)
                          1.0]
          [#:n-bins n-bins (integer-in 1 1024) 128]
          [#:min-samples-leaf min-samples-leaf (or/c #,int32-count #,share) 1]
          [#:min-samples-split min-samples-split
                               (or/c (integer-in 2 2147483647) #,share)
                               2]
          [#:min-impurity-decrease min-impurity-decrease (and/c rational? (>=/c 0)) 0.0]
          [#:bootstrap bootstrap boolean? #t]
          [#:max-samples max-samples #,share 1.0]
          [#:random-state random-state (or/c #f (integer-in 0 18446744073709551615)) 0]
          [#:n-streams n-streams #,int32-count 4]
          [#:max-batch-size max-batch-size #,int32-count 4096]
          [#:resources resources (or/c #f device-resources?) #f])
         random-forest-regressor?]{

The estimator: @racket[fit] is @racket[random-forest-regressor-fit] with
@racket[#:sample-weight] and needs @racket[y]; @racket[predict] is
@racket[random-forest-regressor-predict]; and @racket[score] is the weighted
@racket[r2-score]. It holds its forest as @racket[random-forest-classifier] does.

@examples[#:eval ev #:label #f
(define rfr (fit (random-forest-regressor #:n-estimators 10 #:bootstrap #f) Xt yr))
rfr
(score rfr Xt yr)
(random-forest-regressor-result-forest (random-forest-regressor-model rfr))
]}

@defproc[(random-forest-regressor? [v any/c]) boolean?]{Whether @racket[v] is a random forest regressor estimator.}

@defproc[(random-forest-regressor-model [estimator random-forest-regressor?])
         (or/c #f random-forest-regressor-result?)]{
The @racket[random-forest-regressor-result] of the fit that made @racket[estimator], or
@racket[#f].}

@(close-eval ev)
