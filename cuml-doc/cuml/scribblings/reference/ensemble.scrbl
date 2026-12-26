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

A @deftech{forest model} is a fitted set of decision trees, held on the GPU. It
is a @tech{native model}: release it with @racket[with-native-models] or
@racket[native-model-release!].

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
]

A split that sends values at or below +inf.0 one way is refused: write its
threshold as the largest finite number.}

@defproc[(forest-model->bytes [model forest-model?]
                              [#:resources resources device-resources? (current-device-resources)])
         bytes?]{

@racket[model] in Treelite's binary format. Loading the result gives the same
forest.

@examples[#:eval ev #:label #f
(define copy (bytes->forest-model (forest-model->bytes m)))
(equal? (forest-model->bytes copy) (forest-model->bytes m))
]}

@deftogether[(@defproc[(forest-model? [v any/c]) boolean?]
              @defproc[(forest-model-dtype [model forest-model?]) (or/c 'float32 'float64)]
              @defproc[(forest-model-n-trees [model forest-model?]) exact-positive-integer?]
              @defproc[(forest-model-n-features [model forest-model?]) exact-positive-integer?]
              @defproc[(forest-model-n-outputs [model forest-model?]) exact-positive-integer?])]{

Whether @racket[v] is a forest model, and a model's dtype and sizes: a
classifier has an output for each class, a regressor one for each target. They
can be read after the model is released.

@examples[#:eval ev #:label #f
(list (forest-model-dtype m) (forest-model-n-trees m) (forest-model-n-outputs m))
(with-native-models ([held copy])
  (forest-model-n-trees held))
copy
]}

@(close-eval ev)
