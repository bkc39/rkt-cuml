#lang racket/base

(require (only-in cuml/ensemble
                  random-forest-classifier-result-forest
                  random-forest-regressor-fit
                  random-forest-regressor-predict
                  random-forest-regressor-result
                  random-forest-regressor-result-forest)
         (only-in ffi/unsafe void/reference-sink)
         (only-in racket/list drop make-list range)
         (only-in racket/match match-define)
         (only-in rackunit check-exn check-not-exn)
         (only-in raft device-matrix device-vector list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" on-vector)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/process-memory.rkt" test-process-memory)
         (only-in "private/random-forest-data.rkt" fit-problem)
         (only-in "private/random-forest-refusals.rkt"
                  check-held-nothing
                  count-rows
                  feature-rows
                  option-rows
                  p
                  sample-weight-rows
                  test-predict-refusals
                  test-shape-refusals)
         (only-in "private/random-forest-regressor-refusals.rkt" check-refusals small-fit targets))

(define criterion-rows
  (count-rows 'split-criterion
              '(mae gini entropy #f "mse")
              #:wanted "'mse, 'poisson, 'gamma or 'inverse-gaussian"))

(define before-rows
  `(["X: expected a device-matrix of float32 or float64, got 'X" (on-gpu . X) (n-estimators . 0)]
    ["split-criterion: expected 'mse, 'poisson, 'gamma or 'inverse-gaussian, got 'mae"
     (split-criterion . mae)
     (n-estimators . 0)]
    ["n-estimators: expected an exact integer from 1 to 2147483647, got 0"
     (n-estimators . 0)
     (max-depth . 0)
     (y . (0.0 1.0))]))

(test-gpu "an option outside its range is refused, and the next fit is as before"
  (check-refusals (append option-rows criterion-rows)))

(test-gpu "data and weights that no forest can take are refused, and the next fit is as before"
  (check-refusals (append feature-rows
                          sample-weight-rows
                          `(["y: expected 40 elements, got 2" (y . (0.0 1.0))]
                            ["y: element 1: expected a finite value, got nan"
                             (y . ,(list* 1.0 +nan.0 (drop targets 2)))]
                            ["y: element 0: expected a finite value, got -inf"
                             (y . ,(cons -inf.0 (drop targets 1)))]))))

(test-gpu "of several faults the first argument's is told, the options' in their order"
  (check-refusals before-rows))

(define fit-floats
  (make-keyword-procedure (lambda (keywords values X ys)
                            (keyword-apply random-forest-regressor-fit
                                           keywords
                                           values
                                           X
                                           (if (list? ys)
                                               (on-vector ys 'float32)
                                               ys)
                                           '()))))

(test-gpu "targets that are no device-vector of X's dtype are refused"
  (define X (device-matrix 40 4 #:dtype 'float32))
  (define (check-refused message y)
    (check-cuml-error 'logic
                      (string-append "random-forest-regressor-fit: y: " message)
                      (lambda () (random-forest-regressor-fit X y))))
  (define column (device-matrix 40 1 #:dtype 'float32))
  (for ([y (in-list (list targets column))])
    (check-refused (format "expected a device-vector, got ~e" y) y))
  (check-refused "expected dtype float32 (X's), got float64" (on-vector targets 'float64))
  (check-refused "expected dtype float32 (X's), got int32" (on-vector (range 40) 'int32)))

(test-gpu "there are no class weights"
  (check-exn #rx"class-weight"
             (lambda ()
               (keyword-apply random-forest-regressor-fit
                              '(#:class-weight)
                              '(balanced)
                              (device-matrix 40 4 #:dtype 'float32)
                              (on-vector targets 'float32)
                              '()))))

(test-gpu "one row is in every tree's sample, so it has no out-of-bag score"
  (check-refusals `([,(string-append "oob-score: every tree drew every row; "
                                     "raise #:n-estimators or lower #:max-samples")
                     (X . ((0.0 1.0 2.0 3.0)))
                     (y . (1.0))
                     (oob-score . #t)])))

(test-shape-refusals 'random-forest-regressor-fit fit-floats)

(test-predict-refusals (list (cons "random-forest-regressor-predict" random-forest-regressor-predict))
                       'random-forest-regressor-result
                       random-forest-regressor-result-forest
                       small-fit)

(test-gpu "a result is built only from parts that fit its forest"
  (match-define (random-forest-regressor-result forest importances _ _) (small-fit))
  (define answers (device-vector 40 #:dtype 'float64))
  (define (refused message . parts)
    (check-cuml-error 'logic
                      (string-append "random-forest-regressor-result: " message)
                      (lambda () (apply random-forest-regressor-result parts))))
  (define of-classes
    (random-forest-classifier-result-forest (fit-problem p 'float32 (hasheq 'n-estimators 1))))
  (for ([wrong (in-list (list 'forest of-classes))])
    (refused (format "forest: expected a forest-model of one output, got ~e" wrong)
             wrong
             importances
             #f
             #f))
  (for ([wrong (in-list (list #f
                              '(0.25 0.25 0.25 0.25)
                              (device-vector 3 #:dtype 'float32)
                              (device-vector 4 #:dtype 'float64)))])
    (refused (format "feature-importances: expected a device-vector of 4 float32, got ~e" wrong)
             forest
             wrong
             #f
             #f))
  (refused "oob-score: expected a flonum or #f, got 1/2" forest importances 1/2 answers)
  (for ([wrong (in-list (list #f '(1.0) (device-vector 40 #:dtype 'float32)))])
    (refused (format "oob-prediction: expected a device-vector of float64, got ~e" wrong)
             forest
             importances
             0.5
             wrong))
  (refused (format "oob-prediction: expected #f without an oob-score, got ~e" answers)
           forest
           importances
           #f
           answers)
  (check-not-exn (lambda () (random-forest-regressor-result forest importances 0.5 answers))))

(test-process-memory "a fit that cannot fit is refused before it takes device memory"
  (define n (expt 2 20))
  (define X (list*->device-matrix (make-list n '(0.0 0.0 0.0 0.0)) #:dtype 'float32))
  (define y (on-vector (make-list n 0.0) 'float32))
  (check-held-nothing
   (string-append "random-forest-regressor-fit: needs about 80.1 GiB of GPU "
                  "memory for 1 stream, batches of 524288 nodes and 1024 "
                  "bins; lower #:max-batch-size below 524288 or #:n-bins")
   (lambda () (random-forest-regressor-fit X y #:n-bins 1024 #:n-streams 1 #:max-batch-size n))
   small-fit)
  (void/reference-sink X y))

(test-process-memory "marks that cannot fit are refused before they take device memory"
  (define n 1000000)
  (define X (list*->device-matrix (make-list n '(0.0)) #:dtype 'float32))
  (define y (on-vector (make-list n 0.0) 'float32))
  (check-held-nothing
   (string-append "random-forest-regressor-fit: needs about 931.7 GiB of GPU memory for 4 streams, "
                  "batches of 4096 nodes, 128 bins and out-of-bag marks for 1000000 trees; lower "
                  "#:n-streams, #:max-batch-size below 4096, #:n-bins, or #:n-estimators, or leave "
                  "out #:oob-score")
   (lambda () (random-forest-regressor-fit X y #:n-estimators n #:max-depth 1 #:oob-score #t))
   small-fit)
  (void/reference-sink X y))
