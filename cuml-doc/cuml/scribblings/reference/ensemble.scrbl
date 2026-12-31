#lang scribble/manual
@(require scribble/example
          (only-in racket/runtime-path define-runtime-path)
          (for-syntax racket/base)
          (for-label cuml
                     cuml/ensemble
                     racket/base
                     racket/contract/base
                     racket/file
                     raft))

@(define-runtime-path data "data")
@(define ev
   (parameterize ([current-directory data])
     (make-base-eval #:lang 'racket/base '(require cuml racket/file raft))))
@(define int32-count @racket[(integer-in 1 2147483647)])
@(define share @racket[(and/c (>/c 0) (<=/c 1))])

@title[#:tag "ensemble"]{Tree ensembles}

@defmodule[cuml/ensemble #:no-declare]
@declare-exporting[cuml/ensemble cuml]

A @deftech{forest model} is a fitted set of decision trees, held on the GPU for
prediction. It is a @tech{native model}: release it with
@racket[with-native-models] or @racket[native-model-release!].

@defproc[(bytes->forest-model [bytes bytes?]
                              [#:resources resources device-resources? (current-device-resources)])
         forest-model?]{

Loads a forest from Treelite's binary format, version 4.0 to 4.8, as
@racket[forest-model->bytes] writes it. The bytes are checked in full before
the forest reaches the GPU: bytes that are cut short, malformed or of another
version raise @racket[exn:fail:cuml]. The format has no checksum, so a changed
leaf value or threshold is not detected.

@examples[#:eval ev #:label #f
(define m (bytes->forest-model (file->bytes "forest.tl")))
m
(eval:error (bytes->forest-model (subbytes (file->bytes "forest.tl") 0 200)))
]}

@defproc[(forest-model->bytes [model forest-model?]
                              [#:resources resources device-resources? (current-device-resources)])
         bytes?]{

@racket[model] in Treelite's binary format. Loading the result gives a forest
with the same predictions, bit for bit.

@examples[#:eval ev #:label #f
(define copy (bytes->forest-model (forest-model->bytes m)))
(equal? (forest-model->bytes copy) (forest-model->bytes m))
]}

@defproc[(forest-model-predict [model forest-model?]
                               [X device-matrix?]
                               [#:resources resources device-resources? (current-device-resources)])
         device-matrix?]{

The forest's output for each row of @racket[X]: a matrix of
@racket[(forest-model-n-outputs model)] columns in the forest's dtype. A
regressor's columns are its predictions, a classifier's its classes'
probabilities. A boosted binary forest has one column, the positive class's
probability, or 0 or 1 for a hinge objective. A forest that was saved without
its transform gives raw margins instead. @racket[X] is row-major, of the
forest's dtype and columns. A NaN is a missing value and follows each split's
default branch.
A forest that sets missing values apart with a threshold of @racket[+inf.0]
refuses an @racket[X] that holds @racket[+inf.0]; any other forest takes it.

@examples[#:eval ev #:label #f
(define X (list*->device-matrix '((0 0) (1 0) (+nan.0 3)) #:dtype 'float32))
(device-matrix->list* (forest-model-predict m X))
]}

@defproc[(forest-model-predict-per-tree [model forest-model?]
                                        [X device-matrix?]
                                        [#:resources resources device-resources? (current-device-resources)])
         device-matrix?]{

Each tree's own output, before the forest averages, shifts or transforms it.
Trees with one value per leaf give one column each. Trees with @math{k} values
per leaf give @math{k} adjacent columns each, so tree @math{t}'s value
@math{j} is column @math{tk+j}.

@examples[#:eval ev #:label #f
(device-matrix->list* (forest-model-predict-per-tree m X))
]}

@defproc[(forest-model-leaf-ids [model forest-model?]
                                [X device-matrix?]
                                [#:resources resources device-resources? (current-device-resources)])
         device-matrix?]{

The leaf each row reaches in each tree: an int32 matrix, one column per tree.
Nodes are numbered within a tree, from 0 at the root. A @racket['float32]
forest with a tree of more than 16,777,217 nodes is refused, as nvForest cannot
tell all of its leaves apart. The other two functions refuse it only when its
outputs do not fit a GPU's shared memory: from about 800 @racket['float32]
classes for a prediction, and 25,000 columns for each tree's own output.

@examples[#:eval ev #:label #f
(device-matrix->list* (forest-model-leaf-ids m X))
]}

@deftogether[(@defproc[(forest-model? [v any/c]) boolean?]
              @defproc[(forest-model-dtype [model forest-model?]) (or/c 'float32 'float64)]
              @defproc[(forest-model-n-trees [model forest-model?]) exact-positive-integer?]
              @defproc[(forest-model-n-features [model forest-model?]) exact-positive-integer?]
              @defproc[(forest-model-n-outputs [model forest-model?]) exact-positive-integer?])]{

Whether @racket[v] is a forest model, and a model's dtype and sizes: a
classifier has an output for each class, or a single one if it is a boosted
binary forest, and a regressor one for each target. They
can be read after the model is released.

@examples[#:eval ev #:label #f
(list (forest-model-dtype m) (forest-model-n-trees m) (forest-model-n-outputs m))
(with-native-models ([held copy])
  (forest-model-n-trees held))
copy
]}

@section[#:tag "random-forest-classifier"]{Random forest classification}

@defproc[(random-forest-classifier-fit
          [X device-matrix?]
          [y (or/c device-vector? list?)]
          [#:sample-weight sample-weight (or/c #f device-vector?) #f]
          [#:n-estimators n-estimators #,int32-count 100]
          [#:split-criterion split-criterion (or/c 'gini 'entropy) 'gini]
          [#:max-depth max-depth (or/c #f #,int32-count) #f]
          [#:max-leaf-nodes max-leaf-nodes (or/c #f (integer-in 2 2147483647)) #f]
          [#:max-features max-features
                          (or/c 'sqrt 'log2 #f #,int32-count #,share)
                          'sqrt]
          [#:n-bins n-bins (integer-in 1 1024) 128]
          [#:min-samples-leaf min-samples-leaf (or/c #,int32-count #,share) 1]
          [#:min-samples-split min-samples-split
                               (or/c (integer-in 2 2147483647) #,share)
                               2]
          [#:min-impurity-decrease min-impurity-decrease (and/c rational? (>=/c 0)) 0.0]
          [#:bootstrap bootstrap boolean? #t]
          [#:max-samples max-samples #,share 1.0]
          [#:oob-score oob-score boolean? #f]
          [#:class-weight class-weight (or/c #f 'balanced hash?) #f]
          [#:random-state random-state (or/c #f (integer-in 0 18446744073709551615)) 0]
          [#:n-streams n-streams #,int32-count 4]
          [#:max-batch-size max-batch-size #,int32-count 4096]
          [#:params params (or/c #f hash?) #f]
          [#:resources resources device-resources? (current-device-resources)])
         random-forest-classifier-result?]{

Fits @racket[n-estimators] decision trees to rows drawn from @racket[X] with
replacement, or to all of them without @racket[bootstrap]. @racket[X] is finite,
of either layout, and @racket[y] holds two or more classes: integral numbers on
the device, or a list of reals, strings or symbols.

Each split takes the best threshold among @racket[n-bins] quantiles of
@racket[max-features] sampled columns: a count, a fraction, the square root or
base-2 logarithm of their number, or all with @racket[#f]; the logarithm of one
column is refused. More columns are searched while none gives a split. An exact integer @racket[min-samples-leaf] or
@racket[min-samples-split] is a number of rows, any other real a fraction of
them. A split must lower the impurity, weighted by its node's share of
the tree, by more than @racket[min-impurity-decrease].
@racket[max-leaf-nodes] grows the best split first.

With @racket[bootstrap], rows are drawn in proportion to their weights, and
@racket[max-samples] of them for each tree. Without it, @racket[max-samples] is
1, the weights count in the splits and leaves, and rows of weight 0 are left
out. The minimum sample counts
always count rows. @racket['balanced] weighs each class by the inverse of its
total weight; a hash gives labels their weights. A class that the hash lacks
weighs 1, unless the hash also has a label that is no class: that is refused.

The same @racket[random-state] gives the same forest whatever
@racket[n-streams] and @racket[max-batch-size] are; @racket[#f] draws one.
Weights without @racket[bootstrap] are the exception: their sums round in an
order that varies, unless every sum is exact.

@examples[#:eval ev #:label #f
(define Xt (list*->device-matrix '((0 0) (0 1) (1 0) (5 5) (5 6) (6 5)) #:dtype 'float32))
(define yt '(low low low high high high))
(define r (random-forest-classifier-fit Xt yt #:n-estimators 10 #:bootstrap #f))
(random-forest-classifier-result-forest r)
(eval:error (random-forest-classifier-fit Xt yt #:max-features 3))
]

With @racket[oob-score], each row is also predicted by the trees that did not
draw it, an estimate of the error on new rows. It needs @racket[bootstrap], and
a byte of GPU memory for each row and tree during the fit. A fit whose trees
all drew every row is refused.

@examples[#:eval ev #:label #f
(define o (random-forest-classifier-fit Xt yt #:n-estimators 50 #:oob-score #t))
(random-forest-classifier-result-oob-score o)
(device-matrix->list* (random-forest-classifier-result-oob-decision-function o))
]

Fits on one GPU run one at a time. Each stream holds a histogram for every node
of its batch, so memory grows with @racket[n-streams], @racket[max-batch-size],
@racket[n-bins] and the classes. The fit reserves what it needs first, and is
refused if the GPU has no room, or if the host has less memory than so many
trees need at the least. Running out later, because another thread takes the
memory meanwhile, ends the process.}

@defproc[(random-forest-classifier-params
          [base (or/c #f hash?) #f]
          [#:n-estimators n-estimators #,int32-count 100]
          [#:split-criterion split-criterion (or/c 'gini 'entropy) 'gini]
          [#:max-depth max-depth (or/c #f #,int32-count) #f]
          [#:max-leaf-nodes max-leaf-nodes (or/c #f (integer-in 2 2147483647)) #f]
          [#:max-features max-features
                          (or/c 'sqrt 'log2 #f #,int32-count #,share)
                          'sqrt]
          [#:n-bins n-bins (integer-in 1 1024) 128]
          [#:min-samples-leaf min-samples-leaf (or/c #,int32-count #,share) 1]
          [#:min-samples-split min-samples-split
                               (or/c (integer-in 2 2147483647) #,share)
                               2]
          [#:min-impurity-decrease min-impurity-decrease (and/c rational? (>=/c 0)) 0.0]
          [#:bootstrap bootstrap boolean? #t]
          [#:max-samples max-samples #,share 1.0]
          [#:oob-score oob-score boolean? #f]
          [#:class-weight class-weight (or/c #f 'balanced hash?) #f]
          [#:random-state random-state (or/c #f (integer-in 0 18446744073709551615)) 0]
          [#:n-streams n-streams #,int32-count 4]
          [#:max-batch-size max-batch-size #,int32-count 4096])
         (and/c hash? hash-eq? immutable?)]{
The hyperparameters of @racket[random-forest-classifier-fit] and
@racket[random-forest-classifier], as @racket[kmeans-params].}

@defstruct*[random-forest-classifier-result ([forest forest-model?]
                                             [classes list?]
                                             [label-kind any/c]
                                             [feature-importances device-vector?]
                                             [oob-score (or/c #f flonum?)]
                                             [oob-decision-function (or/c #f device-matrix?)])]{

A fitted classifier: its @tech{forest model}, whose outputs are the classes in
order; the sorted distinct labels; and each column's share of the impurity that
its splits removed, averaged over the trees. The shares sum to 1, or are all 0
if no tree has a split; they count rows, not weights. @racket[label-kind] is
opaque. Release @racket[forest] with @racket[with-native-models]; predictions
then refuse the result.

With @racket[#:oob-score], also the mean probabilities from the trees that did
not draw each row, a row-major @racket['float64] matrix, and the share of rows
whose largest one is their class; otherwise both are @racket[#f]. A row that
every tree drew has @racket[+nan.0] and does not count in the score. The score
ignores the sample weights.

@examples[#:eval ev #:label #f
(random-forest-classifier-result-classes r)
(device-vector->list (random-forest-classifier-result-feature-importances r))
]}

@defproc[(random-forest-classifier-predict
          [result random-forest-classifier-result?]
          [X device-matrix?]
          [#:resources resources device-resources? (current-device-resources)])
         (or/c device-vector? list?)]{

The class of largest probability, the first on ties, as @racket[y] was given: a
device-vector of its dtype, or a list. @racket[X] is finite, row-major and of
the fit's dtype and columns.

@examples[#:eval ev #:label #f
(random-forest-classifier-predict r Xt)
]}

@defproc[(random-forest-classifier-predict-proba
          [result random-forest-classifier-result?]
          [X device-matrix?]
          [#:resources resources device-resources? (current-device-resources)])
         device-matrix?]{

The mean over the trees of each class's share of the row's leaf, a column for
each class: what @racket[forest-model-predict] gives, but a NaN or an infinity in
@racket[X] is refused.

@examples[#:eval ev #:label #f
(device-matrix->list* (random-forest-classifier-predict-proba r Xt))
]}

@defproc[(random-forest-classifier-predict-log-proba
          [result random-forest-classifier-result?]
          [X device-matrix?]
          [#:resources resources device-resources? (current-device-resources)])
         device-matrix?]{

The probabilities' natural logarithms; @racket[-inf.0] where one is 0.

@examples[#:eval ev #:label #f
(device-matrix->list* (random-forest-classifier-predict-log-proba r Xt))
]}

@section[#:tag "random-forest-classifier-estimator"]{Random forest classifier estimator}

@declare-exporting[cuml]

@defproc[(random-forest-classifier
          [params (or/c #f hash?) #f]
          [#:n-estimators n-estimators #,int32-count 100]
          [#:split-criterion split-criterion (or/c 'gini 'entropy) 'gini]
          [#:max-depth max-depth (or/c #f #,int32-count) #f]
          [#:max-leaf-nodes max-leaf-nodes (or/c #f (integer-in 2 2147483647)) #f]
          [#:max-features max-features
                          (or/c 'sqrt 'log2 #f #,int32-count #,share)
                          'sqrt]
          [#:n-bins n-bins (integer-in 1 1024) 128]
          [#:min-samples-leaf min-samples-leaf (or/c #,int32-count #,share) 1]
          [#:min-samples-split min-samples-split
                               (or/c (integer-in 2 2147483647) #,share)
                               2]
          [#:min-impurity-decrease min-impurity-decrease (and/c rational? (>=/c 0)) 0.0]
          [#:bootstrap bootstrap boolean? #t]
          [#:max-samples max-samples #,share 1.0]
          [#:oob-score oob-score boolean? #f]
          [#:class-weight class-weight (or/c #f 'balanced hash?) #f]
          [#:random-state random-state (or/c #f (integer-in 0 18446744073709551615)) 0]
          [#:n-streams n-streams #,int32-count 4]
          [#:max-batch-size max-batch-size #,int32-count 4096]
          [#:resources resources (or/c #f device-resources?) #f])
         random-forest-classifier?]{

The estimator: @racket[fit] is @racket[random-forest-classifier-fit] with
@racket[#:sample-weight] and needs @racket[y]; @racket[predict],
@racket[predict-proba] and @racket[predict-log-proba] are the
@racket[random-forest-classifier-] functions; and @racket[score] is the weighted
@racket[accuracy-score], labels outside @racket[classes] counting as wrong.

@examples[#:eval ev #:label #f
(define rf (fit (random-forest-classifier #:n-estimators 10 #:bootstrap #f) Xt yt))
rf
(score rf Xt yt)
]

A fitted estimator holds its forest on the GPU until it is collected. To free it
sooner, release the forest of its model: the predictions and @racket[score] then
refuse the estimator, and fitting it again grows a new forest.

@examples[#:eval ev #:label #f
(with-native-models ([forest (random-forest-classifier-result-forest
                              (random-forest-classifier-model rf))])
  (predict rf Xt))
(eval:error (predict rf Xt))
(fitted? (fit rf Xt yt))
]}

@defproc[(random-forest-classifier? [v any/c]) boolean?]{Whether @racket[v] is a random forest classifier estimator.}

@defproc[(random-forest-classifier-model [estimator random-forest-classifier?])
         (or/c #f random-forest-classifier-result?)]{
The @racket[random-forest-classifier-result] of the fit that made @racket[estimator], or
@racket[#f].}

@(close-eval ev)

@include-section["random-forest-regressor.scrbl"]
