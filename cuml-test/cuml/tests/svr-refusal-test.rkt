#lang racket/base

(require (only-in cuml/svm
                  svc-fit
                  svr-fit
                  svr-predict
                  svr-result
                  svr-result?
                  svr-result-n-support
                  svr-result-support
                  svr-result-support-vectors)
         (only-in racket/list argmax first make-list)
         (only-in racket/match match match-define)
         (only-in rackunit check-equal? check-not-equal? check-pred check-true test-case)
         (only-in raft device-matrix device-vector->list dtype list->device-vector)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/linear-data.rkt" dtypes on-matrix)
         (only-in "private/linear-refusal-rows.rkt" [with-cell gram-with])
         (only-in "private/svm-data.rkt" check-refused dyadic-blobs dyadic-regression fit-tol)
         (only-in "private/svm-oracle.rkt" narrow narrowed)
         (only-in "private/svm-precomputed.rkt" gram-asymmetric gram-noisy gram-scaled linear-gram)
         (only-in "private/svr-oracle.rkt" half-span initial-gap span-epsilon))

(define-values (rows targets) (dyadic-regression 40 3 17))

(define gram (linear-gram rows))

(define huge (hasheq 'float32 3e38 'float64 1e308))

(define (with-intercept result b dt)
  (struct-copy svr-result result [intercept (list->device-vector (list b) #:dtype dt)]))

(define (with-cell v)
  (match rows
    [(cons (cons _ rest) more) (cons (cons v rest) more)]))

(define (with-target v)
  (match targets
    [(cons _ more) (cons v more)]))

(define no-support
  "svr-fit: y: the targets of positive weight span less than 2·epsilon + tol, so the fit has no support vectors; lower #:epsilon or #:tol")

(define fit-rows
  `(#hasheq((message . "svr-fit: X: expected a device-matrix of float32 or float64, got 'x")
            (raw-X . x))
    #hasheq((message . "svr-fit: y: expected a device-vector, got '(1 2)") (raw-y . (1 2)))
    #hasheq((message
             . "svr-fit: kernel: expected 'linear, 'poly, 'rbf, 'sigmoid or 'precomputed, got 'cubic")
            (#:kernel . cubic))
    #hasheq((message . "svr-fit: X: expected a square kernel matrix, got 40x3")
            (#:kernel . precomputed))
    #hasheq((message . "svr-fit: gamma: expected 'scale, 'auto or a finite real at least 0, got -1.0")
            (#:kernel . precomputed)
            (#:gamma . -1.0)
            (X . ,gram))
    #hasheq((message . "svr-fit: degree: expected an exact integer from 0 to 2147483647, got 2.5")
            (#:kernel . precomputed)
            (#:degree . 2.5)
            (X . ,gram))
    #hasheq((message . "svr-fit: X: row 0, column 1: expected a finite value, got nan")
            (#:kernel . precomputed)
            (X . ,(gram-with gram 0 1 +nan.0)))
    #hasheq((message . "svr-fit: X: element (0, 1) is ")
            (#:kernel . precomputed)
            (X . ,(gram-asymmetric gram)))
    #hasheq((message . "svr-fit: X: element (0, 1) is ")
            (#:kernel . precomputed)
            (X . ,(gram-noisy gram 23)))
    #hasheq((message . ,no-support) (#:kernel . precomputed) (#:epsilon . 100) (X . ,gram))
    #hasheq((message . "svr-fit: degree: expected an exact integer from 0 to 2147483647, got -1")
            (#:degree . -1))
    #hasheq((message . "svr-fit: gamma: expected 'scale, 'auto or a finite real at least 0, got -1.0")
            (#:gamma . -1.0))
    #hasheq((message . "svr-fit: coef0: expected a finite real, got +nan.0") (#:coef0 . +nan.0))
    #hasheq((message . "svr-fit: C: expected a positive finite real, got 0") (#:C . 0))
    #hasheq((message . "svr-fit: C: expected a positive finite real, got -1.0") (#:C . -1.0))
    #hasheq((message . "svr-fit: C: expected a positive finite real, got +nan.0") (#:C . +nan.0))
    #hasheq((message . "svr-fit: C: expected a positive finite real, got +inf.0") (#:C . +inf.0))
    #hasheq((message . "svr-fit: tol: expected a positive finite real, got 0") (#:tol . 0))
    #hasheq((message . "svr-fit: epsilon: expected a nonnegative finite real, got -0.1")
            (#:epsilon . -0.1))
    #hasheq((message . "svr-fit: epsilon: expected a nonnegative finite real, got +nan.0")
            (#:epsilon . +nan.0))
    #hasheq((message . "svr-fit: epsilon: expected a nonnegative finite real, got +inf.0")
            (#:epsilon . +inf.0))
    #hasheq((message . "svr-fit: tol: expected a positive finite real, got 0")
            (#:epsilon . -1)
            (#:tol . 0))
    #hasheq((message . "svr-fit: epsilon: expected a nonnegative finite real, got -1")
            (#:cache-size . -1)
            (#:epsilon . -1))
    #hasheq((message . "svr-fit: cache-size: expected a positive finite real, got -1")
            (#:cache-size . -1))
    #hasheq((message . "svr-fit: max-iter: expected an exact integer from 1 to 2147483647, got 0")
            (#:max-iter . 0))
    #hasheq((message
             . "svr-fit: nochange-steps: expected an exact integer from 0 to 2147483647, got -1")
            (#:nochange-steps . -1))
    #hasheq((message . "svr-fit: sample-weight: expected a device-vector or #f, got 'w")
            (#:sample-weight . w))
    #hasheq((message . "svr-fit: y: expected 40 elements, got 2") (y . (0.0 1.0)))
    #hasheq((message . "svr-fit: y: element 0: expected a finite value, got nan")
            (y . ,(with-target +nan.0)))
    #hasheq((message . "svr-fit: y: element 0: expected a finite value, got inf")
            (y . ,(with-target +inf.0)))
    #hasheq((message . "svr-fit: sample-weight: row 0: expected a finite value, got nan")
            (host-weights . ,(cons +nan.0 (make-list 39 1.0))))
    #hasheq((message . "svr-fit: sample-weight: negative weight -1 at row 0")
            (host-weights . ,(cons -1.0 (make-list 39 1.0))))
    #hasheq((message . "svr-fit: sample-weight: no row has positive weight")
            (host-weights . ,(make-list 40 0.0)))
    #hasheq((message . "svr-fit: X: row 0, column 0: expected a finite value, got nan")
            (X . ,(with-cell +nan.0)))
    #hasheq((message . "svr-fit: gamma 'scale: X has zero variance; pass a numeric #:gamma")
            (X . ,(make-list 40 '(1.5 1.5 1.5))))
    #hasheq((message . "svr-fit: the kernel can overflow (bound ") (#:gamma . 1e30))
    #hasheq((message . "svr-fit: the kernel can overflow (bound ")
            (#:kernel . poly)
            (#:degree . 40)
            (#:coef0 . 1)
            (#:gamma . 1e10))
    #hasheq((message
             .
             "svr-fit: cache-size: 1e+06 MiB overflows the kernel cache's index for 40 rows; pass at most ")
            (#:cache-size . 1e6))
    #hasheq((message . ,no-support) (y . ,(make-list 40 2.0)))
    #hasheq((message . ,no-support) (#:epsilon . 100))))

(define float32-rows
  `(#hasheq((message . "svr-fit: epsilon: 1e+39 overflows float32") (#:epsilon . 1e39))
    #hasheq((message
             .
             "svr-fit: sample-weight: row 0: C*w overflows float32; lower #:C or rescale the weights")
            (host-weights . ,(cons 1e38 (make-list 39 1.0)))
            (#:C . 10))
    #hasheq((message . "svr-fit: y: element 0: |y| + epsilon can overflow float32; rescale y")
            (y . ,(with-target 3e38))
            (#:epsilon . 1e38))
    #hasheq((message
             .
             "svr-fit: cache-size: 16384 MiB overflows the kernel cache's index for 40 rows; pass at most ")
            (#:cache-size . 16384))
    #hasheq((message . "svr-fit: X: the kernel matrix can overflow float32 (bound ")
            (#:kernel . precomputed)
            (X . ,(gram-scaled gram 1e36)))
    #hasheq((message . "svr-fit: X: element (0, 1) is ")
            (#:kernel . precomputed)
            (X . ,(gram-with (gram-scaled gram 1e36) 0 1 0.5)))))

(define float64-rows
  `(#hasheq((message . "svr-fit: y: element 0: |y| + epsilon can overflow float64; rescale y")
            (y . ,(with-target 1e308)))
    #hasheq((message
             .
             "svr-fit: sample-weight: row 0: C*w overflows float64; lower #:C or rescale the weights")
            (host-weights . ,(cons 1e300 (make-list 39 1.0)))
            (#:C . 1e10))
    #hasheq((message . "svr-fit: X: the kernel matrix can overflow float64 (bound ")
            (#:kernel . precomputed)
            (X . ,(gram-scaled gram 1e306)))))

(define (fit-call dt row)
  (define X (hash-ref row 'raw-X (lambda () (on-matrix (hash-ref row 'X rows) dt))))
  (define y
    (hash-ref row 'raw-y (lambda () (list->device-vector (hash-ref row 'y targets) #:dtype dt))))
  (define given
    (for/hasheq ([(key v) (in-hash row)]
                 #:when (keyword? key))
      (values key v)))
  (define kws
    (match (hash-ref row 'host-weights #f)
      [#f given]
      [w (hash-set given '#:sample-weight (list->device-vector w #:dtype dt))]))
  (define pairs (sort (hash->list kws) keyword<? #:key car))
  (lambda () (keyword-apply svr-fit (map car pairs) (map cdr pairs) (list X y))))

(test-gpu "every svr-fit refusal, in both dtypes"
  (for* ([dt (in-list dtypes)]
         [row (in-list fit-rows)])
    (define message (hash-ref row 'message))
    (test-case (format "~a ~a" dt message)
      (check-refused message (fit-call dt row)))))

(test-gpu "what overflows float32 or float64"
  (for* ([(dt narrowing-rows) (in-parallel '(float32 float64) (list float32-rows float64-rows))]
         [row (in-list narrowing-rows)])
    (define message (hash-ref row 'message))
    (test-case message
      (check-refused message (fit-call dt row)))))

(test-gpu "y's dtype must be X's, and a fit needs a row"
  (check-refused
   "svr-fit: y: expected dtype float64 (X's), got float32"
   (lambda () (svr-fit (on-matrix rows 'float64) (list->device-vector targets #:dtype 'float32))))
  (for ([dt (in-list dtypes)])
    (check-refused "svr-fit: X: expected at least 1 row, got 0"
                   (lambda ()
                     (svr-fit (device-matrix 0 3 #:dtype dt) (list->device-vector '() #:dtype dt))))
    (check-refused no-support
                   (lambda ()
                     (svr-fit (on-matrix (list (first rows)) dt)
                              (list->device-vector (list (first targets)) #:dtype dt)
                              #:gamma 1.0)))))

(test-gpu "epsilon 0, and 1e-50 that narrows to 0 in float32, fit"
  (define X (on-matrix rows 'float32))
  (define y (list->device-vector targets #:dtype 'float32))
  (check-pred svr-result? (svr-fit X y #:epsilon 0))
  (check-equal? (svr-result-n-support (svr-fit X y #:epsilon 1e-50))
                (svr-result-n-support (svr-fit X y #:epsilon 0))))

(test-gpu "tol 0 is refused at once"
  (define started (current-inexact-milliseconds))
  (check-refused "svr-fit: tol:" (fit-call 'float64 (hasheq '#:tol 0)))
  (check-true (< (- (current-inexact-milliseconds) started) 1000)))

(test-gpu "predict refusals"
  (define r64 (svr-fit (on-matrix rows 'float64) (list->device-vector targets #:dtype 'float64)))
  (define-values (blob-rows labels) (dyadic-blobs 40 3 17))
  (define svc (svc-fit (on-matrix blob-rows 'float64) labels))
  (check-refused "svr-predict: result: expected an svr-result, got 'r"
                 (lambda () (svr-predict 'r (on-matrix rows 'float64))))
  (check-refused "svr-predict: result: expected an svr-result, got #<svc-result>"
                 (lambda () (svr-predict svc (on-matrix rows 'float64))))
  (check-refused "svr-predict: X: expected a device-matrix of float64, got"
                 (lambda () (svr-predict r64 (on-matrix rows 'float32))))
  (check-refused "svr-predict: X: expected 3 columns, got 2"
                 (lambda () (svr-predict r64 (on-matrix '((1.0 2.0)) 'float64))))
  (check-refused "svr-predict: X: row 0, column 0: expected a finite value, got nan"
                 (lambda () (svr-predict r64 (on-matrix (with-cell +nan.0) 'float64))))
  (check-refused
   "svr-predict: cache-size: expected a positive value, got -1"
   (lambda () (svr-predict (struct-copy svr-result r64 [cache-size -1.0]) (on-matrix rows 'float64))))
  (check-refused "svr-predict: n-features-in: expected an exact positive integer, got #f"
                 (lambda ()
                   (svr-predict (struct-copy svr-result r64 [n-features-in #f])
                                (on-matrix rows 'float64))))
  (check-refused "svr-predict: gamma: expected a flonum for kernel rbf, got #f"
                 (lambda ()
                   (svr-predict (struct-copy svr-result r64 [gamma #f]) (on-matrix rows 'float64))))
  (for ([b (in-list (list +nan.0 (hash-ref huge 'float64)))])
    (check-refused "svr-predict: intercept: expected a finite value with |b| + "
                   (lambda ()
                     (svr-predict (with-intercept r64 b 'float64) (on-matrix rows 'float64)))))
  (check-equal? (dtype (svr-result-support-vectors r64)) 'float64))

(define (refused? dt extremes ε)
  (< (initial-gap dt extremes ε) (narrow dt fit-tol)))

(define (check-z dt X ys ε #:weights [w #f] #:extremes [extremes ys])
  (define (fit)
    (svr-fit (on-matrix X dt)
             (list->device-vector ys #:dtype dt)
             #:sample-weight (and w (list->device-vector w #:dtype dt))
             #:epsilon ε
             #:tol fit-tol
             #:gamma 1.0))
  (if (refused? dt extremes ε)
      (check-refused no-support fit)
      (check-true (positive? (svr-result-n-support (fit))))))

(test-gpu "the fit is refused exactly when the initial gap is below tol"
  (for* ([dt (in-list dtypes)]
         [seed (in-list '(1 2))])
    (define-values (X y) (dyadic-regression 60 3 seed))
    (define ys (narrowed dt y))
    (test-case (format "~a seed ~a" dt seed)
      (for ([k (in-range -4 5)])
        (check-z dt X ys (span-epsilon dt ys fit-tol k))))))

(test-gpu "the refusal is predicted from the float32 targets, not the doubles they came from"
  (define-values (X y) (dyadic-regression 60 3 47))
  (define doubles
    (for/list ([v (in-list y)])
      (+ v (/ 1.0 3))))
  (define ys (narrowed 'float32 doubles))
  (define ε (span-epsilon 'float32 doubles fit-tol 0))
  (check-not-equal? (refused? 'float32 ys ε) (refused? 'float32 doubles ε))
  (check-z 'float32 X ys ε))

(test-gpu "a span of exactly 2·epsilon + tol is fitted"
  (define tol (expt 2.0 -10))
  (for ([dt (in-list dtypes)])
    (define-values (X y) (dyadic-regression 60 3 1))
    (define ys (narrowed dt y))
    (define ε (half-span ys tol))
    (check-equal? (initial-gap dt ys ε) tol)
    (check-true (positive? (svr-result-n-support (svr-fit (on-matrix X dt)
                                                          (list->device-vector ys #:dtype dt)
                                                          #:epsilon ε
                                                          #:tol tol
                                                          #:gamma 1.0))))))

(test-gpu "a zero-weight extreme row is left out of the span"
  (for ([dt (in-list dtypes)])
    (define-values (X y) (dyadic-regression 60 3 9))
    (define ys (narrowed dt y))
    (define top (argmax values ys))
    (define w
      (for/list ([v (in-list ys)])
        (if (= v top) 0.0 1.0)))
    (define kept
      (for/list ([v (in-list ys)]
                 [wi (in-list w)]
                 #:when (positive? wi))
        v))
    (check-true (> (- top (apply max kept)) (* 3 fit-tol)))
    (for ([k (in-list '(-1 0 1))])
      (check-z dt X ys (span-epsilon dt kept fit-tol k) #:weights w #:extremes kept))
    (check-refused no-support
                   (lambda ()
                     (svr-fit (on-matrix X dt)
                              (list->device-vector ys #:dtype dt)
                              #:sample-weight (list->device-vector w #:dtype dt)
                              #:epsilon (+ (half-span kept) fit-tol))))))

(test-gpu "precomputed predict refusals"
  (for ([dt (in-list dtypes)])
    (define G (on-matrix gram dt))
    (define p (svr-fit G (list->device-vector targets #:dtype dt) #:kernel 'precomputed))
    (define support (device-vector->list (svr-result-support p)))
    (define (outside index)
      (struct-copy svr-result
                   p
                   [support
                    (list->device-vector (append (cdr support) (list index)) #:dtype 'int32)]))
    (define forged
      `((,(struct-copy svr-result p [cache-size -1.0])
         "cache-size: expected a positive value, got -1")
        (,(struct-copy svr-result p [n-features-in #f])
         "n-features-in: expected an exact positive integer, got #f")
        (,(struct-copy svr-result p [kernel 'rbf] [support-vectors G])
         "gamma: expected a flonum for kernel rbf, got #f")
        (,(with-intercept p +nan.0 dt) "intercept: expected a finite value with |b| + ")
        (,(with-intercept p (hash-ref huge dt) dt) "intercept: expected a finite value with |b| + ")
        ,@(if (eq? dt 'float32)
              `((,(struct-copy svr-result p [coef0 1e39]) "coef0: expected a value finite in float32")
                (,(struct-copy svr-result p [cache-size 1e39])
                 "cache-size: expected a value finite in float32"))
              '())))
    (test-case (format "~a" dt)
      (check-refused "svr-predict: X: expected 40 columns, got 41"
                     (lambda () (svr-predict p (on-matrix (map (lambda (r) (cons 0.0 r)) gram) dt))))
      (check-refused "svr-predict: X: row 0, column 1: expected a finite value, got nan"
                     (lambda () (svr-predict p (on-matrix (gram-with gram 0 1 +nan.0) dt))))
      (for ([f (in-list forged)])
        (match-define (list result message) f)
        (test-case message
          (check-refused (format "svr-predict: ~a" message) (lambda () (svr-predict result G)))))
      (for ([index (in-list '(40 -1))])
        (check-refused (format "svr-predict: support: element ~a: expected an index below 40, got ~a"
                               (- (length support) 1)
                               index)
                       (lambda () (svr-predict (outside index) G))))
      (check-refused
       "svr-predict: support-vectors: expected none for kernel 4"
       (lambda () (svr-predict (struct-copy svr-result p [support-vectors (on-matrix rows dt)]) G)))
      (when (eq? dt 'float32)
        (check-refused "svr-predict: X: the kernel rows can overflow float32 (bound "
                       (lambda () (svr-predict p (on-matrix (gram-scaled gram 1e36) dt))))))))
