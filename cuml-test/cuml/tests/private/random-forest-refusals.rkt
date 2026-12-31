#lang racket/base

(require (only-in cuml native-model-release!)
         (only-in racket/dict in-dict)
         (only-in racket/hash hash-union)
         (only-in racket/list make-list range take)
         (only-in racket/match match match-define)
         (only-in rackunit check-equal? test-case)
         (only-in raft device-matrix device-vector list*->device-matrix list->device-vector)
         (only-in raft/tests/private/collect drain-finalizers!)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in raft/tests/private/probe probe-pool-used)
         (only-in "common-data.rkt" host)
         (only-in "cuml-error.rkt" check-cuml-error prefixed)
         (only-in "device-memory.rkt" process-device-bytes)
         (only-in "estimator-data.rkt" apply-options hash-remove*)
         (only-in "linear-refusal-rows.rkt" with-cell)
         (only-in "random-forest-data.rkt" grid-problem grown-of problem-codes problem-features)
         (only-in "svm-data.rkt" refusal-rows))

(provide check-fit-refusals
         check-held-nothing
         count-rows
         feature-rows
         features
         fit-changed
         huge
         option-rows
         p
         rows
         sample-weight-rows
         test-predict-refusals
         test-shape-refusals)

(define rows 40)
(define p (grid-problem rows 3 2))
(define features (problem-features p))
(define huge (expt 10 400))

(define count-most "an exact integer from 1 to 2147483647")

(define max-features-wanted
  "'sqrt, 'log2, #f, an exact integer of at least 1, or a fraction in (0, 1]")

(define (count-rows key bads #:wanted [wanted count-most])
  (for/list ([bad (in-list bads)])
    (list (format "~a: expected ~a, got ~e" key wanted bad) (cons key bad))))

;; What every random forest's options refuse: each row a message, and the options
;; that it is of.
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
    ,@(count-rows 'bootstrap '(1 yes) #:wanted "#t or #f")))

(define (weights-with . firsts)
  (append firsts (make-list (- rows (length firsts)) 1.0)))

(define sample-weight-rows
  `(["sample-weight: expected a device-vector or #f, got '(1.0)" (sample-weight . (1.0))]
    ["sample-weight: expected 40 elements, got 3" (weights float32 1.0 2.0 3.0)]
    ["sample-weight: expected float32, got float64" (weights float64 ,@(weights-with))]
    ["sample-weight: element 1: expected at least 0, got -1"
     (weights float32 ,@(weights-with 1.0 -1.0))]
    ["sample-weight: element 2: expected a finite value, got nan"
     (weights float32 ,@(weights-with 1.0 1.0 +nan.0))]
    ["sample-weight: element 0: expected a finite value, got inf"
     (weights float32 ,@(weights-with +inf.0))]
    ["sample-weight: expected a positive sum, got 0" (weights float32 ,@(make-list rows 0.0))]))

(define feature-rows
  `(["X: row 3, column 1: expected a finite value, got inf" (X . ,(with-cell features 3 1 +inf.0))]
    ["X: row 0, column 2: expected a finite value, got nan" (X . ,(with-cell features 0 2 +nan.0))]))

(define data-keys '(X dtype on-gpu y weights))

;; A fit of features and y with changes: options, or one of data-keys. target
;; puts y on the device, given its dtype.
(define (fit-changed fit y changes #:target [target (lambda (given _) given)])
  (match-define (hash-table ['X X] ['dtype dt] ['on-gpu on-gpu] ['y ys] ['weights weights])
    (hash-union (hasheq 'X features 'dtype 'float32 'on-gpu #f 'y y 'weights #f)
                changes
                #:combine (lambda (_ given) given)))
  (define w
    (match weights
      [#f #f]
      [(cons weight-dtype ws) (list->device-vector ws #:dtype weight-dtype)]))
  (apply-options fit
                 (hash-union (hasheq 'sample-weight w)
                             (hash-remove* changes data-keys)
                             #:combine (lambda (_ given) given))
                 (or on-gpu (list*->device-matrix X #:dtype dt))
                 (target ys dt)))

;; Each row of table is refused by fit-of, and leaves small-fit's forest as it
;; was.
(define (check-fit-refusals name fit-of small-fit table)
  (define before (grown-of (small-fit)))
  (for ([row (in-list (refusal-rows table))])
    (define message (hash-ref row 'message))
    (test-case message
      (check-cuml-error 'logic
                        (format "~a: ~a" name message)
                        (lambda () (fit-of (hash-remove row 'message))))
      (check-equal? (grown-of (small-fit)) before))))

;; fit takes a matrix, as many numbers as it has rows to learn from, and
;; keywords.
(define (test-shape-refusals name fit)
  (define (check-refused message X ys)
    (check-cuml-error 'logic (format "~a: ~a" name message) (lambda () (fit X ys))))
  (define ys (problem-codes p))

  ;; X has a NaN, so that no fit starts even where this check is lost.
  (test-gpu "more trees than the host's memory holds are refused before X is read"
    (define many 8192)
    (define X (list*->device-matrix (make-list many '(+nan.0)) #:dtype 'float32))
    (check-cuml-error
     'out-of-memory
     (prefixed (format "~a: needs at least " name)
               #px"^[0-9.]+ GiB of host memory for 2147483647 trees; lower #:n-estimators$")
     (lambda () (fit X (range many) #:n-estimators 2147483647))))

  (test-gpu "an X that holds no floats is refused before y is read"
    (for ([X (in-list (list (device-matrix 40 4 #:dtype 'int32)
                            (device-vector 40 #:dtype 'float32)))])
      (check-refused (format "X: expected a device-matrix of float32 or float64, got ~e" X) X 'y)))

  (test-gpu "an X without rows or columns is refused"
    (check-refused "X: expected at least 1 row, got 0"
                   (device-matrix 0 4 #:dtype 'float32)
                   (list->device-vector '() #:dtype 'float32))
    (check-refused "X: expected at least 1 column, got 0" (device-matrix 40 0 #:dtype 'float32) ys))

  (test-gpu "'log2 of one column is refused, and 'sqrt of one takes it"
    (define X (list*->device-matrix (map (lambda (row) (take row 1)) features) #:dtype 'float32))
    (define (grow max-features)
      (grown-of (fit X ys #:n-estimators 2 #:max-features max-features)))
    (check-cuml-error 'logic
                      (format "~a: max-features: 'log2 of 1 column is 0" name)
                      (lambda () (grow 'log2)))
    (check-equal? (grow 'sqrt) (grow #f))))

;; predictions pairs names with predictions of small-fit's result, a kind whose
;; forest is forest-of's.
(define (test-predict-refusals predictions kind forest-of small-fit)
  (define (check-refused message r X)
    (for ([(name predict) (in-dict predictions)])
      (test-case (format "~a: ~a" name message)
        (check-cuml-error 'logic (format "~a: ~a" name message) (lambda () (predict r X))))))

  (test-gpu "an X that the forest cannot answer is refused"
    (define r (small-fit))
    (define d (device-matrix 2 4 #:dtype 'float64))
    (for ([X (in-list (list '((1.0 2.0)) d))])
      (check-refused (format "X: expected a device-matrix of float32, got ~e" X) r X))
    (define (refused message X)
      (check-refused message r X))
    (refused "X: expected 4 columns, got 3" (device-matrix 2 3 #:dtype 'float32))
    (refused "X: expected row-major, got col-major 5x4"
             (device-matrix 5 4 #:dtype 'float32 #:layout 'col-major))
    (refused "X: expected at least 1 row, got 0" (device-matrix 0 4 #:dtype 'float32))
    (for ([v (in-list '(+nan.0 +inf.0 -inf.0))]
          [name (in-list '("nan" "inf" "-inf"))])
      (refused (format "X: row 7, column 3: expected a finite value, got ~a" name)
               (list*->device-matrix (with-cell features 7 3 v) #:dtype 'float32)))
    (match-define (cons (cons _ predict) _) predictions)
    (define X (list*->device-matrix features #:dtype 'float32))
    (check-equal? (host (predict r X)) (host (predict (small-fit) X))))

  (test-gpu "what is not a result, or holds a released forest, does not predict"
    (define X (list*->device-matrix features #:dtype 'float32))
    (define r (small-fit))
    (define forest (forest-of r))
    (check-refused (format "result: expected a ~a, got ~e" kind forest) forest X)
    (native-model-release! forest)
    (check-refused "model: expected a live model, got a released one" r X)))

;; fit is refused with message, and neither the refusals nor the next fit find
;; memory held.
(define (check-held-nothing message fit small-fit)
  (define (refused)
    (check-cuml-error 'out-of-memory message fit))
  (refused)
  (drain-finalizers!)
  (define held (process-device-bytes))
  (define used (probe-pool-used 0))
  (for ([_ (in-range 3)])
    (refused))
  (drain-finalizers!)
  (check-equal? (probe-pool-used 0) used)
  (check-equal? (process-device-bytes) held)
  (define before (grown-of (small-fit)))
  (check-equal? (grown-of (small-fit)) before))
