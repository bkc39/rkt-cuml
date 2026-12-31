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
          [#:oob-score oob-score boolean? #f]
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

With @racket[oob-score], each row is also predicted by the trees that did not
draw it, an estimate of the error on new rows. It needs @racket[bootstrap], and
a byte of GPU memory for each row and tree during the fit. A fit whose trees
all drew every row is refused.

@examples[#:eval ev #:label #f
(define o (random-forest-regressor-fit Xt yr #:n-estimators 50 #:oob-score #t))
(random-forest-regressor-result-oob-score o)
(device-vector->list (random-forest-regressor-result-oob-prediction o))
]

@racket['mse] fits targets that vary little beside their size less their median,
and adds it back to the leaves. In @racket['float32] those are targets with a
standard deviation under about 6% of their mean, or with half of those that
differ from their median within about 4% of it; in @racket['float64] they are far
closer. Such a forest can differ from that of Python's cuML.

Some targets are refused:

@itemlist[
@item{those that vary too little for the other criteria: use @racket['mse] or
@racket['float64];}
@item{those that vary so little that a sum over the trees rounds it away, with
@racket['mse] too: use @racket['float64] or fewer trees;}
@item{those too large or too small for their dtype: rescale them.}]

In @racket['float32], three kinds of targets give a poor forest and no error:

@itemlist[
@item{a tenth or more of them far from the rest, with @racket['poisson],
@racket['gamma] or @racket['inverse-gaussian]: the forest may not fit the rest.
Use @racket['mse] or @racket['float64].}
@item{more than half of them far from the others, with @racket['mse]: the forest
may not fit the others. Use @racket['float64].}
@item{a few of them far from the rest, where the rest lie within about 5e-7 of
their median: the sum over the trees may round their differences away. Use
@racket['mse] with @racket['float64].}]

The same @racket[random-state] gives the same forest where the GPU's sums are
exact, as those of small whole numbers are: the sums of the targets and, without
@racket[bootstrap], of the weights and of their products with the targets.
Elsewhere a @racket['float64] forest differs from run to run, in its last digits
and sometimes in its splits, and a @racket['float32] one rarely does. To repeat
it, round the targets and those weights to multiples of a power of two, such as
1/64.}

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
          [#:oob-score oob-score boolean? #f]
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
importance, as in @racket[random-forest-classifier-result]. With
@racket[#:oob-score], also the mean prediction of the trees that did not draw
each row, in @racket['float64], and its @racket[r2-score]; otherwise both are
@racket[#f]. A row that every tree drew has @racket[+nan.0] and does not count
in the score. The score ignores the sample weights. Release @racket[forest] with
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
          [#:oob-score oob-score boolean? #f]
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
