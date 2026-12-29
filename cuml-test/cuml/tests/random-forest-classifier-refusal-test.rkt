#lang racket/base

(require (only-in cuml native-model-release!)
         (only-in cuml/ensemble
                  random-forest-classifier-fit
                  random-forest-classifier-predict
                  random-forest-classifier-predict-log-proba
                  random-forest-classifier-predict-proba
                  random-forest-classifier-result
                  random-forest-classifier-result-forest)
         (only-in ffi/unsafe void/reference-sink)
         (only-in racket/dict in-dict)
         (only-in racket/hash hash-union)
         (only-in racket/list drop index-of list-set make-list range take)
         (only-in racket/match match match-define)
         (only-in rackunit check-equal? test-case)
         (only-in raft device-matrix device-vector list*->device-matrix list->device-vector)
         (only-in raft/tests/private/collect drain-finalizers!)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in raft/tests/private/probe probe-pool-used)
         (only-in "private/cuml-error.rkt" check-cuml-error prefixed)
         (only-in "private/device-memory.rkt" process-device-bytes)
         (only-in "private/estimator-data.rkt" apply-options hash-remove*)
         (only-in "private/linear-refusal-rows.rkt" with-cell)
         (only-in "private/process-memory.rkt" test-process-memory)
         (only-in "private/random-forest-data.rkt"
                  fit-problem
                  grid-problem
                  grown-of
                  problem-codes
                  problem-features)
         (only-in "private/svm-data.rkt" refusal-rows))

(define rows 40)
(define p (grid-problem rows 3 2))
(define codes (problem-codes p))
(define features (problem-features p))
(define huge (expt 10 400))

(define (weights-with . firsts)
  (append firsts (make-list (- rows (length firsts)) 1.0)))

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

(define count-most "an exact integer from 1 to 2147483647")

(define max-features-wanted
  "'sqrt, 'log2, #f, an exact integer of at least 1, or a fraction in (0, 1]")

(define (count-rows key bads #:wanted [wanted count-most])
  (for/list ([bad (in-list bads)])
    (list (format "~a: expected ~a, got ~e" key wanted bad) (cons key bad))))

(define option-rows
  `(,@(count-rows 'n-estimators '(0 1.5 #f 2147483648))
    ,@(count-rows 'n-streams '(0 2.0 #f))
    ,@(count-rows 'max-batch-size '(0 -7 1e3))
    ,@(count-rows 'n-bins '(0 1025 128.0) #:wanted "an exact integer from 1 to 1024")
    ,@(count-rows 'max-depth '(0 -1 2.5))
    ,@(count-rows 'max-leaf-nodes '(1 -1 2.5) #:wanted "an exact integer from 2 to 2147483647")
    ,@(count-rows 'random-state
                  (list -1 0.5 (expt 2 64))
                  #:wanted "an exact integer from 0 to 18446744073709551615")
    ,@(count-rows 'min-samples-leaf '(0 -1))
    ,@(count-rows 'min-samples-split '(0 1) #:wanted "an exact integer from 2 to 2147483647")
    ,@(count-rows 'min-samples-leaf
                  '(0.0 1.01 -0.5 +nan.0 +inf.0 #f)
                  #:wanted "an exact integer of at least 1, or a fraction in (0, 1]")
    ,@(count-rows 'min-samples-split
                  '(0.0 1.01 -0.5 +nan.0 +inf.0 #f)
                  #:wanted "an exact integer of at least 2, or a fraction in (0, 1]")
    ,@(count-rows 'max-features '(0 -3))
    ,@(count-rows 'max-features '(auto 0.0 1.01 +nan.0 +inf.0) #:wanted max-features-wanted)
    ["max-features: expected a whole number from 1 to the 4 columns of X, got 5" (max-features . 5)]
    ,@(count-rows 'min-impurity-decrease
                  (list -0.1 +nan.0 +inf.0 huge #f)
                  #:wanted "a nonnegative finite real")
    ["min-impurity-decrease: 1e+39 overflows float32" (min-impurity-decrease . 1e39)]
    ,@(count-rows 'max-samples '(0 0.0 1.01 -1 +nan.0 +inf.0 #f) #:wanted "a fraction in (0, 1]")
    ["max-samples: given without bootstrap; expected 1.0" (max-samples . 0.5) (bootstrap . #f)]
    ["max-samples: 0.01 of 40 rows is none" (max-samples . 0.01)]
    ["max-samples: 1e-46 rounds to 0 in float32" (max-samples . 1e-46)]
    ["max-features: 1e-46 rounds to 0 in float32" (max-features . 1e-46)]
    ["max-samples: 0.0 rounds to 0 in float32" (max-samples . ,(/ huge))]
    ,@(count-rows 'bootstrap '(1 yes) #:wanted "#t or #f")
    ,@(count-rows 'split-criterion '(mse #f "gini") #:wanted "'gini or 'entropy")))

(define class-weight-wanted "#f, 'balanced or a hash from labels to positive finite reals")

(define weight-rows
  `(,@(count-rows 'class-weight
                  (list 'auto (hash 0 0.0) (hash 0 -1) (hash 0 +inf.0) (hash 0 huge))
                  #:wanted class-weight-wanted)
    ["class-weight: classes (1 2) are not in class-weight" (class-weight . ,(hash 0 1.0 7 2.0))]
    ["sample-weight: expected a device-vector or #f, got '(1.0)" (sample-weight . (1.0))]
    ["sample-weight: expected 40 elements, got 3" (weights float32 1.0 2.0 3.0)]
    ["sample-weight: expected float32, got float64" (weights float64 ,@(weights-with))]
    ["sample-weight: element 1: expected at least 0, got -1"
     (weights float32 ,@(weights-with 1.0 -1.0))]
    ["sample-weight: element 2: expected a finite value, got nan"
     (weights float32 ,@(weights-with 1.0 1.0 +nan.0))]
    ["sample-weight: element 0: expected a finite value, got inf"
     (weights float32 ,@(weights-with +inf.0))]
    ["sample-weight: expected a positive sum, got 0" (weights float32 ,@(make-list rows 0.0))]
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
    ["X: row 3, column 1: expected a finite value, got inf" (X . ,(with-cell features 3 1 +inf.0))]
    ["X: row 0, column 2: expected a finite value, got nan" (X . ,(with-cell features 0 2 +nan.0))]))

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

(define data-keys '(X dtype on-gpu y weights))

(define (fit-of changes)
  (match-define (hash-table ['X X] ['dtype dt] ['on-gpu on-gpu] ['y y] ['weights weights])
    (hash-union (hasheq 'X features 'dtype 'float32 'on-gpu #f 'y codes 'weights #f)
                changes
                #:combine (lambda (_ given) given)))
  (define w
    (match weights
      [#f #f]
      [(cons weight-dtype ws) (list->device-vector ws #:dtype weight-dtype)]))
  (apply-options random-forest-classifier-fit
                 (hash-union (hasheq 'sample-weight w)
                             (hash-remove* changes data-keys)
                             #:combine (lambda (_ given) given))
                 (or on-gpu (list*->device-matrix X #:dtype dt))
                 y))

(define base-options (hasheq 'n-estimators 3 'n-streams 1))

(define (small-fit)
  (fit-problem p 'float32 base-options))

(define (check-fit-refusals table)
  (define before (grown-of (small-fit)))
  (for ([row (in-list (refusal-rows table))])
    (define message (hash-ref row 'message))
    (test-case message
      (check-cuml-error 'logic
                        (string-append "random-forest-classifier-fit: " message)
                        (lambda () (fit-of (hash-remove row 'message))))
      (check-equal? (grown-of (small-fit)) before))))

(test-gpu "an option outside its range is refused, and the next fit is as before"
  (check-fit-refusals option-rows))

(test-gpu "weights that no forest can take are refused, and the next fit is as before"
  (check-fit-refusals weight-rows))

(test-gpu "data that no forest can take are refused, and the next fit is as before"
  (check-fit-refusals data-rows))

(test-gpu "of several faults the first argument's is told, the options' in their order"
  (check-fit-refusals before-rows))

;; X has a NaN, so that no fit starts even where this check is lost.
(test-gpu "more trees than the host's memory holds are refused before X is read"
  (define classes 8192)
  (define X (list*->device-matrix (make-list classes '(+nan.0)) #:dtype 'float32))
  (check-cuml-error
   'out-of-memory
   (prefixed "random-forest-classifier-fit: needs at least "
             #px"^[0-9.]+ GiB of host memory for 2147483647 trees; lower #:n-estimators$")
   (lambda () (random-forest-classifier-fit X (range classes) #:n-estimators 2147483647))))

(test-gpu "an X that holds no floats is refused before its labels are read"
  (for ([X (in-list (list (device-matrix 40 4 #:dtype 'int32) (device-vector 40 #:dtype 'float32)))])
    (check-cuml-error
     'logic
     (format "random-forest-classifier-fit: X: expected a device-matrix of float32 or float64, got ~e"
             X)
     (lambda () (random-forest-classifier-fit X 'y)))))

(test-gpu "an X without rows or columns is refused"
  (for ([X (in-list (list (device-matrix 0 4 #:dtype 'float32)
                          (device-matrix 40 0 #:dtype 'float32)))]
        [y (in-list (list (list->device-vector '() #:dtype 'int32) codes))]
        [message (in-list '("X: expected at least 1 row, got 0"
                            "X: expected at least 1 column, got 0"))])
    (check-cuml-error 'logic
                      (string-append "random-forest-classifier-fit: " message)
                      (lambda () (random-forest-classifier-fit X y)))))

(test-gpu "'log2 of one column is refused, and 'sqrt of one takes it"
  (define X (list*->device-matrix (map (lambda (row) (take row 1)) features) #:dtype 'float32))
  (define (fit max-features)
    (random-forest-classifier-fit X codes #:n-estimators 2 #:max-features max-features))
  (check-cuml-error 'logic
                    "random-forest-classifier-fit: max-features: 'log2 of 1 column is 0"
                    (lambda () (fit 'log2)))
  (check-equal? (grown-of (fit 'sqrt)) (grown-of (fit #f))))

(define predictions
  (list (cons "random-forest-classifier-predict" random-forest-classifier-predict)
        (cons "random-forest-classifier-predict-proba" random-forest-classifier-predict-proba)
        (cons "random-forest-classifier-predict-log-proba"
              random-forest-classifier-predict-log-proba)))

(define (check-predictions-refused message r X)
  (for ([(name predict) (in-dict predictions)])
    (test-case (format "~a: ~a" name message)
      (check-cuml-error 'logic (string-append name ": " message) (lambda () (predict r X))))))

(test-gpu "an X that the forest cannot answer is refused"
  (define r (small-fit))
  (define d (device-matrix 2 4 #:dtype 'float64))
  (for ([X (in-list (list '((1.0 2.0)) d))])
    (check-predictions-refused (format "X: expected a device-matrix of float32, got ~e" X) r X))
  (define (refused message X)
    (check-predictions-refused message r X))
  (refused "X: expected 4 columns, got 3" (device-matrix 2 3 #:dtype 'float32))
  (refused "X: expected row-major, got col-major 5x4"
           (device-matrix 5 4 #:dtype 'float32 #:layout 'col-major))
  (refused "X: expected at least 1 row, got 0" (device-matrix 0 4 #:dtype 'float32))
  (for ([v (in-list '(+nan.0 +inf.0 -inf.0))]
        [name (in-list '("nan" "inf" "-inf"))])
    (refused (format "X: row 7, column 3: expected a finite value, got ~a" name)
             (list*->device-matrix (with-cell features 7 3 v) #:dtype 'float32)))
  (check-equal? (random-forest-classifier-predict r (list*->device-matrix features #:dtype 'float32))
                (random-forest-classifier-predict (small-fit)
                                                  (list*->device-matrix features #:dtype 'float32))))

(test-gpu "what is not a result, or holds a released forest, does not predict"
  (define X (list*->device-matrix features #:dtype 'float32))
  (define r (small-fit))
  (define forest (random-forest-classifier-result-forest r))
  (check-predictions-refused (format "result: expected a random-forest-classifier-result, got ~e"
                                     forest)
                             forest
                             X)
  (native-model-release! forest)
  (check-predictions-refused "model: expected a live model, got a released one" r X))

(test-gpu "a result is built only from parts that fit its forest"
  (define r (small-fit))
  (match-define (random-forest-classifier-result fitted labels own-kind own-importances) r)
  (define (refused message forest classes kind [importances own-importances])
    (check-cuml-error 'logic
                      (string-append "random-forest-classifier-result: " message)
                      (lambda () (random-forest-classifier-result forest classes kind importances))))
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
             wrong)))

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
  (define (refused)
    (check-cuml-error 'out-of-memory
                      (string-append "random-forest-classifier-fit: needs about 1250.3 GiB of GPU "
                                     "memory for 4 streams, batches of 4096 nodes, 1000 classes "
                                     "and 1024 bins; lower #:n-streams, #:max-batch-size below "
                                     "4096, or #:n-bins")
                      (lambda () (random-forest-classifier-fit X labels #:n-bins 1024))))
  (refused)
  (drain-finalizers!)
  (define held (process-device-bytes))
  (define used (probe-pool-used 0))
  (for ([_ (in-range 3)])
    (refused))
  (drain-finalizers!)
  (check-equal? (probe-pool-used 0) used)
  (check-equal? (process-device-bytes) held)
  (void/reference-sink X)
  (define before (grown-of (small-fit)))
  (check-equal? (grown-of (small-fit)) before))
