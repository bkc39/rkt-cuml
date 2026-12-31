#lang racket/base

(require (only-in cuml/ensemble
                  random-forest-classifier-fit
                  random-forest-classifier-predict
                  random-forest-classifier-predict-log-proba
                  random-forest-classifier-predict-proba
                  random-forest-classifier-result
                  random-forest-classifier-result-forest)
         (only-in ffi/unsafe void/reference-sink)
         (only-in racket/list drop index-of list-set make-list)
         (only-in racket/match match-define)
         (only-in rackunit check-not-exn)
         (only-in raft device-matrix device-vector list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/process-memory.rkt" test-process-memory)
         (only-in "private/random-forest-data.rkt" fit-problem problem-codes)
         (only-in "private/random-forest-refusals.rkt"
                  check-fit-refusals
                  check-held-nothing
                  count-rows
                  feature-rows
                  fit-changed
                  huge
                  option-rows
                  p
                  rows
                  sample-weight-rows
                  test-predict-refusals
                  test-shape-refusals))

(define codes (problem-codes p))

(define (weightless c)
  (for/list ([code (in-list codes)])
    (if (= code c) 0.0 1.0)))

(define (weights-by-class first-of-0 of-0 of-others)
  (define weights
    (for/list ([code (in-list codes)])
      (if (= code 0) of-0 of-others)))
  (list-set weights (index-of codes 0) first-of-0))

(define vanished
  (format "class-weight: row ~a: the weight times its class weight is 0 in float64; ~a"
          (index-of codes 0)
          "rescale the class weights"))

(define criterion-rows (count-rows 'split-criterion '(mse #f "gini") #:wanted "'gini or 'entropy"))

(define class-weight-wanted "#f, 'balanced or a hash from labels to positive finite reals")

(define weight-rows
  `(,@(count-rows 'class-weight
                  (list 'auto (hash 0 0.0) (hash 0 -1) (hash 0 +inf.0) (hash 0 huge))
                  #:wanted class-weight-wanted)
    ["class-weight: classes (1 2) are not in class-weight" (class-weight . ,(hash 0 1.0 7 2.0))]
    ,@sample-weight-rows
    ["y: class 1 has no weight" (weights float32 ,@(weightless 1)) (class-weight . balanced)]
    ["y: class \"b\" has no weight"
     (weights float32 ,@(weightless 1))
     (class-weight . balanced)
     (y . ,(for/list ([c (in-list codes)])
             (vector-ref #("a" "b" "c") c)))]
    [,vanished
     (weights float32 ,@(weights-by-class 1e-30 1.0 1.0))
     (class-weight . ,(hash 0 1e-300 1 1.0 2 1.0))]
    [,vanished
     (dtype . float64)
     (weights float64 ,@(weights-by-class 5e-324 1.0 0.001))
     (class-weight . balanced)]
    ["sample-weight: the weights add up to 1.1235582092889474e+308; rescale them"
     (dtype . float64)
     (weights float64 ,@(make-list rows (expt 2.0 1018)))]))

(define data-rows
  `(["y: expected 40 elements, got 2" (y . (0 1))]
    ["y: expected at least two classes, got one (5)" (y . ,(make-list rows 5))]
    ["y: expected integral class labels, got 1.5" (y . ,(cons 1.5 (drop codes 1)))]
    [,(string-append "y: expected a device-vector of int32, int64, float32 or float64, "
                     "or a list of reals, strings or symbols, got '(0 1 . 2)")
     (y . (0 1 . 2))]
    ["y: expected labels of one kind (reals, strings or symbols), got 0 and \"b\"" (y . (0 "b"))]
    ,@feature-rows))

(define before-rows
  `(["y: expected 40 elements, got 2" (y . (5 5)) (class-weight . ,(hash 0 1.0))]
    ["X: expected a device-matrix of float32 or float64, got 'X"
     (on-gpu . X)
     (y . q)
     (n-estimators . 0)]
    ["split-criterion: expected 'gini or 'entropy, got 'mse"
     (split-criterion . mse)
     (n-estimators . 0)
     (class-weight . auto)]
    ["n-estimators: expected an exact integer from 1 to 2147483647, got 0"
     (n-estimators . 0)
     (max-depth . 0)
     (class-weight . auto)
     (y . (0 1))]))

(define (fit-of changes)
  (fit-changed random-forest-classifier-fit codes changes))

(define base-options (hasheq 'n-estimators 3 'n-streams 1))

(define (small-fit)
  (fit-problem p 'float32 base-options))

(define (check-refusals table)
  (check-fit-refusals 'random-forest-classifier-fit fit-of small-fit table))

(test-gpu "an option outside its range is refused, and the next fit is as before"
  (check-refusals (append option-rows criterion-rows)))

(test-gpu "weights that no forest can take are refused, and the next fit is as before"
  (check-refusals weight-rows))

(test-gpu "data that no forest can take are refused, and the next fit is as before"
  (check-refusals data-rows))

(test-gpu "of several faults the first argument's is told, the options' in their order"
  (check-refusals before-rows))

(test-shape-refusals 'random-forest-classifier-fit random-forest-classifier-fit)

(test-predict-refusals
 (list (cons "random-forest-classifier-predict" random-forest-classifier-predict)
       (cons "random-forest-classifier-predict-proba" random-forest-classifier-predict-proba)
       (cons "random-forest-classifier-predict-log-proba" random-forest-classifier-predict-log-proba))
 'random-forest-classifier-result
 random-forest-classifier-result-forest
 small-fit)

(test-gpu "a result is built only from parts that fit its forest"
  (define r (small-fit))
  (match-define (random-forest-classifier-result fitted labels own-kind own-importances _ _) r)
  (define shares (device-matrix 40 3 #:dtype 'float64))
  (define (refused message forest classes kind [importances own-importances] [score #f] [means #f])
    (check-cuml-error
     'logic
     (string-append "random-forest-classifier-result: " message)
     (lambda () (random-forest-classifier-result forest classes kind importances score means))))
  (define (refused-oob message score means)
    (refused message fitted labels own-kind own-importances score means))
  (refused "classes: expected 3, one for each output of the forest, got 2" fitted '(0 1) own-kind)
  (refused "classes: expected 3, one for each output of the forest, got 4" fitted '(0 1 2 3) own-kind)
  (refused "classes: expected a list of labels of the result's label kind, got '(0 1 \"c\")"
           fitted
           '(0 1 "c")
           own-kind)
  (refused "forest: expected a forest-model, got 'forest" 'forest labels own-kind)
  (refused "label-kind: expected the label kind of a fitted result, got 'kind" fitted labels 'kind)
  (for ([classes (in-list '((0 0 1) (0 2 1) (2 1 0)))])
    (refused (format "classes: expected distinct labels in increasing order, got ~e" classes)
             fitted
             classes
             own-kind))
  (for ([wrong (in-list (list #f
                              '(0.25 0.25 0.25 0.25)
                              (device-vector 3 #:dtype 'float32)
                              (device-vector 4 #:dtype 'float64)
                              (device-matrix 2 2 #:dtype 'float32)))])
    (refused (format "feature-importances: expected a device-vector of 4 float32, got ~e" wrong)
             fitted
             labels
             own-kind
             wrong))
  (refused-oob "oob-score: expected a flonum or #f, got 1/2" 1/2 shares)
  (for ([wrong (in-list (list #f
                              '((0.5 0.25 0.25))
                              (device-vector 40 #:dtype 'float64)
                              (device-matrix 40 3 #:dtype 'float32)
                              (device-matrix 40 2 #:dtype 'float64)))])
    (refused-oob
     (format "oob-decision-function: expected a device-matrix of float64, 3 columns wide, got ~e"
             wrong)
     0.5
     wrong))
  (refused-oob (format "oob-decision-function: expected #f without an oob-score, got ~e" shares)
               #f
               shares)
  (check-not-exn
   (lambda () (random-forest-classifier-result fitted labels own-kind own-importances 0.5 shares))))

(define many-classes 1000)

(test-process-memory "a fit that cannot fit is refused before it takes device memory"
  (define n 8192)
  (define X
    (list*->device-matrix (for/list ([i (in-range n)])
                            (list (/ i 8.0) (/ (modulo (* 7 i) 64) 8.0)))
                          #:dtype 'float32))
  (define labels
    (for/list ([i (in-range n)])
      (modulo i many-classes)))
  (check-held-nothing (string-append "random-forest-classifier-fit: needs about 1250.3 GiB of GPU "
                                     "memory for 4 streams, batches of 4096 nodes, 1000 classes "
                                     "and 1024 bins; lower #:n-streams, #:max-batch-size below "
                                     "4096, or #:n-bins")
                      (lambda () (random-forest-classifier-fit X labels #:n-bins 1024))
                      small-fit)
  (void/reference-sink X))
