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

@title[#:tag "ensemble"]{Tree ensembles}

@defmodule[cuml/ensemble]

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

@(close-eval ev)
