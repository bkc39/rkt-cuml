#lang racket/base

(require (only-in cuml/svm
                  svc-decision-function
                  svc-fit
                  svc-predict
                  svc-result
                  svc-result?
                  svc-result-dual-coef
                  svc-result-intercept
                  svc-result-kernel
                  svc-result-support
                  svc-result-support-vectors)
         (only-in cuml/svm/private/kernel precomputed?)
         (only-in math/flonum flprev)
         (only-in racket/list make-list)
         (only-in racket/match match match-define)
         (only-in rackunit check-equal? check-not-exn check-pred check-true test-case)
         (only-in raft device-matrix device-vector->list dtype list->device-vector)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/linear-data.rkt" dtypes on-matrix)
         (only-in "private/linear-refusal-rows.rkt" [with-cell gram-with])
         (only-in "private/svm-data.rkt" check-refused dyadic-blobs result->svm-fit)
         (only-in "private/svm-oracle.rkt" decision-bound)
         (only-in "private/svm-precomputed.rkt" gram-asymmetric gram-noisy gram-scaled linear-gram))

(define-values (rows labels) (dyadic-blobs 40 3 17))

(define gram (linear-gram rows))

(define (scaled by)
  (for/list ([row (in-list rows)])
    (map (lambda (v) (* by v)) row)))

(define (with-cell v)
  (match rows
    [(cons (cons _ rest) more) (cons (cons v rest) more)]))

(define huge (hasheq 'float32 3e38 'float64 1e308))

(define (with-intercept result b)
  (struct-copy svc-result
               result
               [intercept
                (list->device-vector (list b) #:dtype (dtype (svc-result-intercept result)))]))

(define (weights at-zero)
  (for/list ([l (in-list labels)])
    (if (= l at-zero) 0.0 1.0)))

(define (faint at)
  (for/list ([l (in-list labels)])
    (if (= l at) 1e-45 1.0)))

(define word-labels
  (for/list ([l (in-list labels)])
    (if (= l 1) "yes" "no")))

(define negative-weights (cons -1.0 (make-list 39 1.0)))

(define heavy-weights (make-list 40 1e10))

(define float32-overflow-boundary (- (expt 2.0 128) (expt 2.0 103)))

(define fit-rows
  `(#hasheq((message
             . "svc-fit: kernel: expected 'linear, 'poly, 'rbf, 'sigmoid or 'precomputed, got 'cubic")
            (#:kernel . cubic))
    #hasheq((message . "svc-fit: X: expected a square kernel matrix, got 40x3")
            (#:kernel . precomputed))
    #hasheq((message . "svc-fit: X: expected a square kernel matrix, got 40x3")
            (#:kernel . precomputed)
            (y . ,(make-list 40 0)))
    #hasheq((message . "svc-fit: gamma: expected 'scale, 'auto or a finite real at least 0, got -1.0")
            (#:kernel . precomputed)
            (#:gamma . -1.0)
            (X . ,gram))
    #hasheq((message . "svc-fit: degree: expected an exact integer from 0 to 2147483647, got 2.5")
            (#:kernel . precomputed)
            (#:degree . 2.5)
            (X . ,gram))
    #hasheq((message . "svc-fit: coef0: expected a finite real, got +nan.0")
            (#:kernel . precomputed)
            (#:coef0 . +nan.0)
            (X . ,gram))
    #hasheq((message . "svc-fit: X: row 0, column 1: expected a finite value, got nan")
            (#:kernel . precomputed)
            (X . ,(gram-with gram 0 1 +nan.0)))
    #hasheq((message . "svc-fit: X: element (0, 1) is ")
            (#:kernel . precomputed)
            (X . ,(gram-asymmetric gram)))
    #hasheq((message . "svc-fit: X: element (0, 1) is ")
            (#:kernel . precomputed)
            (X . ,(gram-noisy gram 23)))
    #hasheq((message
             .
             "svc-fit: cache-size: 1e+06 MiB overflows the kernel cache's index for 40 rows; pass at most ")
            (#:kernel . precomputed)
            (#:cache-size . 1e6)
            (X . ,gram))
    #hasheq((message . "svc-fit: degree: expected an exact integer from 0 to 2147483647, got -1")
            (#:degree . -1))
    #hasheq((message . "svc-fit: degree: expected an exact integer from 0 to 2147483647, got 2.5")
            (#:degree . 2.5))
    #hasheq((message . "svc-fit: gamma: expected 'scale, 'auto or a finite real at least 0, got -1.0")
            (#:gamma . -1.0))
    #hasheq((message . "svc-fit: gamma: expected 'scale, 'auto or a finite real at least 0, got 1000")
            (#:gamma . ,(expt 10 400)))
    #hasheq((message . "svc-fit: coef0: expected a finite real, got +nan.0") (#:coef0 . +nan.0))
    #hasheq((message . "svc-fit: coef0: expected a finite real, got 1000") (#:coef0 . ,(expt 10 400)))
    #hasheq((message . "svc-fit: C: expected a positive finite real, got 0") (#:C . 0))
    #hasheq((message . "svc-fit: C: expected a positive finite real, got -1.0") (#:C . -1.0))
    #hasheq((message . "svc-fit: C: expected a positive finite real, got +nan.0") (#:C . +nan.0))
    #hasheq((message . "svc-fit: C: expected a positive finite real, got 1000")
            (#:C . ,(expt 10 400)))
    #hasheq((message
             . "svc-fit: C: expected a positive real representable as a nonzero flonum, got 1/1000")
            (#:C . ,(expt 10 -400)))
    #hasheq((message . "svc-fit: tol: expected a positive finite real, got 0") (#:tol . 0))
    #hasheq((message . "svc-fit: tol: expected a positive finite real, got -1") (#:tol . -1))
    #hasheq((message
             . "svc-fit: tol: expected a positive real representable as a nonzero flonum, got 1/1000")
            (#:tol . ,(expt 10 -400)))
    #hasheq((message . "svc-fit: cache-size: expected a positive finite real, got -1")
            (#:cache-size . -1))
    #hasheq((message . "svc-fit: C: expected a positive finite real, got 0")
            (#:cache-size . -1)
            (#:tol . 0)
            (#:C . 0))
    #hasheq((message . "svc-fit: tol: expected a positive finite real, got 0")
            (#:cache-size . -1)
            (#:tol . 0))
    #hasheq((message . "svc-fit: max-iter: expected an exact integer from 1 to 2147483647, got 0")
            (#:max-iter . 0))
    #hasheq((message
             . "svc-fit: nochange-steps: expected an exact integer from 0 to 2147483647, got -1")
            (#:nochange-steps . -1))
    #hasheq((message . "svc-fit: sample-weight: expected a device-vector or #f, got 'w")
            (#:sample-weight . w))
    #hasheq((message . "svc-fit: y: expected 40 elements, got 2") (y . (0 1)))
    #hasheq((message . "svc-fit: y: expected two classes, got one (0)") (y . ,(make-list 40 0)))
    #hasheq((message
             . "svc-fit: y: expected two classes, got 3 (0 1 ...); multiclass svc is not supported")
            (y . ,(for/list ([i (in-range 40)])
                    (modulo i 3))))
    #hasheq((message . "svc-fit: y: expected integral class labels, got 1.5")
            (y . ,(cons 1.5 (cdr labels))))
    #hasheq((message . "svc-fit: X: row 0, column 0: expected a finite value, got nan")
            (X . ,(with-cell +nan.0)))
    #hasheq((message . "svc-fit: X: row 0, column 0: expected a finite value, got inf")
            (X . ,(with-cell +inf.0)))
    #hasheq((message . "svc-fit: gamma 'scale: X has zero variance; pass a numeric #:gamma")
            (X . ,(make-list 40 '(1.5 1.5 1.5))))
    #hasheq((message . "svc-fit: sample-weight: class 0 has no row of positive weight")
            (host-weights . ,(make-list 40 0.0)))
    #hasheq((message . "svc-fit: sample-weight: negative weight -1 at row 0")
            (host-weights . ,negative-weights))
    #hasheq((message . "svc-fit: sample-weight: class 1 has no row of positive weight")
            (host-weights . ,(weights 1)))
    #hasheq((message . "svc-fit: sample-weight: class \"yes\" has no row of positive weight")
            (y . ,word-labels)
            (host-weights . ,(weights 1)))
    #hasheq((message . "svc-fit: sample-weight: class \"no\" has no row of positive weight")
            (y . ,word-labels)
            (host-weights . ,(weights 0)))
    #hasheq((message . "svc-fit: sample-weight: row 0: expected a finite value, got nan")
            (host-weights . ,(cons +nan.0 (make-list 39 1.0))))
    #hasheq((message . "svc-fit: the kernel can overflow (bound ") (#:gamma . 1e30))
    #hasheq((message
             .
             "svc-fit: cache-size: 1e+06 MiB overflows the kernel cache's index for 40 rows; pass at most ")
            (#:cache-size . 1e6))
    #hasheq((message . "svc-fit: the fit has no support vectors; lower #:tol or raise #:max-iter")
            (#:tol . 3))))

(define float32-rows
  `(#hasheq((message . "svc-fit: C: 1e+39 overflows float32") (#:C . 1e39))
    #hasheq((message . "svc-fit: C: 1e-50 rounds to 0 in float32") (#:C . 1e-50))
    #hasheq((message . "svc-fit: tol: 1e-50 rounds to 0 in float32") (#:tol . 1e-50))
    #hasheq((message . "svc-fit: gamma: 1e+39 overflows float32") (#:gamma . 1e39))
    #hasheq((message . "svc-fit: coef0: -1e+39 overflows float32") (#:coef0 . -1e39))
    #hasheq((message . "svc-fit: gamma: expected a value finite in float32, got ")
            (X . ,(scaled 1e-20)))
    #hasheq((message . "svc-fit: sample-weight: class 1 has no row of positive weight")
            (#:C . 0.1)
            (host-weights . ,(faint 1)))
    #hasheq((message . "svc-fit: X: row 0: expected a squared norm of at most") (X . ,(scaled 1e19)))
    #hasheq((message
             .
             "svc-fit: sample-weight: row 0: C*w overflows float32; lower #:C or rescale the weights")
            (#:C . 1e30)
            (host-weights . ,heavy-weights))
    #hasheq((message . "svc-fit: C: 3.4028235677973366e+38 overflows float32")
            (#:C . ,float32-overflow-boundary))
    #hasheq((message . "svc-fit: the kernel can overflow (bound ")
            (#:kernel . poly)
            (#:degree . 40)
            (#:coef0 . 1)
            (#:gamma . 1))
    #hasheq((message . "svc-fit: X: the kernel matrix can overflow float32 (bound ")
            (#:kernel . precomputed)
            (X . ,(gram-scaled gram 1e36)))
    #hasheq((message . "svc-fit: X: element (0, 1) is ")
            (#:kernel . precomputed)
            (X . ,(gram-with (gram-scaled gram 1e36) 0 1 0.5)))))

(define float64-rows
  `(#hasheq((message
             .
             "svc-fit: sample-weight: row 0: C*w overflows float64; lower #:C or rescale the weights")
            (#:C . 1e300)
            (host-weights . ,heavy-weights))
    #hasheq((message . "svc-fit: X: the kernel matrix can overflow float64 (bound ")
            (#:kernel . precomputed)
            (X . ,(gram-scaled gram 1e306)))))

(define (fit-call dt row)
  (define X (on-matrix (hash-ref row 'X rows) dt))
  (define y (hash-ref row 'y labels))
  (define given
    (for/hasheq ([(key v) (in-hash row)]
                 #:when (keyword? key))
      (values key v)))
  (define kws
    (match (hash-ref row 'host-weights #f)
      [#f given]
      [w (hash-set given '#:sample-weight (list->device-vector w #:dtype dt))]))
  (define pairs (sort (hash->list kws) keyword<? #:key car))
  (lambda () (keyword-apply svc-fit (map car pairs) (map cdr pairs) (list X y))))

(test-gpu "every fit refusal, in both dtypes"
  (for* ([dt (in-list dtypes)]
         [row (in-list fit-rows)])
    (define message (hash-ref row 'message))
    (test-case (format "~a ~a" dt message)
      (check-refused message (fit-call dt row)))))

(test-gpu "what narrows to 0 or infinity in float32 or float64, an overlong row and a steep poly kernel"
  (for* ([(dt narrowing-rows) (in-parallel '(float32 float64) (list float32-rows float64-rows))]
         [row (in-list narrowing-rows)])
    (define message (hash-ref row 'message))
    (test-case message
      (check-refused message (fit-call dt row)))))

(test-gpu "C at float32's rounding boundary is accepted below it"
  (for ([C (in-list (list (flprev float32-overflow-boundary) 3.4028235e38))])
    (check-pred svc-result? (svc-fit (on-matrix rows 'float32) labels #:C C))))

(test-gpu "a fit on no rows is refused"
  (for ([dt (in-list dtypes)])
    (check-refused
     "svc-fit: X: expected at least 1 row, got 0"
     (lambda () (svc-fit (device-matrix 0 3 #:dtype dt) (list->device-vector '() #:dtype 'int32))))))

(test-gpu "tol 0 is refused at once"
  (for ([tol (in-list (list 0 (expt 10 -400)))])
    (define started (current-inexact-milliseconds))
    (check-refused "svc-fit: tol:" (fit-call 'float64 (hasheq '#:tol tol)))
    (check-true (< (- (current-inexact-milliseconds) started) 1000))))

(test-gpu "predict and decision refusals"
  (define r64 (svc-fit (on-matrix rows 'float64) labels))
  (define r32 (svc-fit (on-matrix rows 'float32) labels))
  (define r32-sigmoid (svc-fit (on-matrix rows 'float32) labels #:kernel 'sigmoid))
  (define p32 (svc-fit (on-matrix gram 'float32) labels #:kernel 'precomputed))
  (define p64 (svc-fit (on-matrix gram 'float64) labels #:kernel 'precomputed))
  (define forged
    `((,(struct-copy svc-result r32-sigmoid [coef0 1e39]) "coef0: expected a value finite in float32")
      (,(struct-copy svc-result p32 [coef0 1e39]) "coef0: expected a value finite in float32")
      (,(struct-copy svc-result r32 [gamma 1e39]) "gamma: expected a value finite in float32")
      (,(struct-copy svc-result r32 [cache-size 1e39])
       "cache-size: expected a value finite in float32")
      (,(struct-copy svc-result p32 [cache-size 1e39])
       "cache-size: expected a value finite in float32")
      (,(struct-copy svc-result r32 [cache-size -1.0])
       "cache-size: expected a positive value, got -1")
      (,(struct-copy svc-result r64 [cache-size -1.0])
       "cache-size: expected a positive value, got -1")
      (,(struct-copy svc-result p64 [cache-size -1.0])
       "cache-size: expected a positive value, got -1")
      (,(struct-copy svc-result r64 [n-features-in #f])
       "n-features-in: expected an exact positive integer, got #f")
      (,(struct-copy svc-result p32 [n-features-in #f])
       "n-features-in: expected an exact positive integer, got #f")
      (,(struct-copy svc-result r32 [gamma #f]) "gamma: expected a flonum for kernel rbf, got #f")
      (,(struct-copy svc-result p32 [kernel 'rbf] [support-vectors (on-matrix gram 'float32)])
       "gamma: expected a flonum for kernel rbf, got #f")
      ,@(for*/list ([result (in-list (list r32 r64 p32 p64))]
                    [b (in-list (list +nan.0 (hash-ref huge (dtype (svc-result-intercept result)))))])
          `(,(with-intercept result b) "intercept: expected a finite value with |b| + "))))
  (for ([apply-svc (in-list (list svc-predict svc-decision-function))]
        [who (in-list '(svc-predict svc-decision-function))])
    (check-refused (format "~a: result: expected an svc-result, got 'r" who)
                   (lambda () (apply-svc 'r (on-matrix rows 'float64))))
    (check-refused (format "~a: X: expected a device-matrix of float64, got" who)
                   (lambda () (apply-svc r64 (on-matrix rows 'float32))))
    (check-refused (format "~a: X: expected 3 columns, got 2" who)
                   (lambda () (apply-svc r64 (on-matrix '((1.0 2.0)) 'float64))))
    (check-refused (format "~a: X: row 0, column 0: expected a finite value, got nan" who)
                   (lambda () (apply-svc r64 (on-matrix (with-cell +nan.0) 'float64))))
    (check-refused (format "~a: the kernel can overflow (bound " who)
                   (lambda () (apply-svc r32 (on-matrix (scaled (expt 2 11)) 'float32))))
    (check-refused (format "~a: X: row 0: expected a squared norm of at most" who)
                   (lambda () (apply-svc r32 (on-matrix (scaled 1e19) 'float32))))
    (for ([f (in-list forged)])
      (match-define (list result message) f)
      (define dt (dtype (svc-result-dual-coef result)))
      (define X (on-matrix (if (precomputed? (svc-result-kernel result)) gram rows) dt))
      (test-case (format "~a ~a ~a ~a" who (svc-result-kernel result) dt message)
        (check-refused (format "~a: ~a" who message) (lambda () (apply-svc result X)))))))

(test-gpu "cache-size only batches predict: the same labels, decisions within twice R1's bound"
  (define r64 (svc-fit (on-matrix rows 'float64) labels))
  (define r32 (svc-fit (on-matrix rows 'float32) labels))
  (define (applied result)
    (define X (on-matrix rows (dtype (svc-result-support-vectors result))))
    (list (svc-predict result X) (device-vector->list (svc-decision-function result X))))
  (for ([original (in-list (list r32 r64 r64))]
        [size (in-list '(8200.0 8200.0 1e39))])
    (check-equal? (applied (struct-copy svc-result original [cache-size size])) (applied original)))
  (define tiny (svc-fit (on-matrix rows 'float32) labels #:cache-size 1e-50))
  (match-define (list tiny-labels tiny-decisions) (applied tiny))
  (match-define (list whole-labels whole-decisions)
    (applied (struct-copy svc-result tiny [cache-size 1024.0])))
  (check-equal? tiny-labels whole-labels)
  (define fit (result->svm-fit tiny))
  (for ([x (in-list rows)]
        [batched (in-list tiny-decisions)]
        [whole (in-list whole-decisions)])
    (check-true (<= (abs (- (inexact->exact batched) (inexact->exact whole)))
                    (* 2 (decision-bound fit 'float32 x))))))

(test-gpu "precomputed predict and decision refusals"
  (for ([dt (in-list dtypes)])
    (define G (on-matrix gram dt))
    (define p (svc-fit G labels #:kernel 'precomputed))
    (define support (device-vector->list (svc-result-support p)))
    (define (outside index)
      (struct-copy svc-result
                   p
                   [support
                    (list->device-vector (append (cdr support) (list index)) #:dtype 'int32)]))
    (for ([apply-svc (in-list (list svc-predict svc-decision-function))]
          [who (in-list '(svc-predict svc-decision-function))])
      (test-case (format "~a ~a" dt who)
        (check-refused (format "~a: X: expected 40 columns, got 39" who)
                       (lambda () (apply-svc p (on-matrix (map cdr gram) dt))))
        (check-refused (format "~a: X: row 0, column 1: expected a finite value, got nan" who)
                       (lambda () (apply-svc p (on-matrix (gram-with gram 0 1 +nan.0) dt))))
        (for ([index (in-list '(40 -1))])
          (check-refused (format "~a: support: element ~a: expected an index below 40, got ~a"
                                 who
                                 (- (length support) 1)
                                 index)
                         (lambda () (apply-svc (outside index) G))))
        (for ([g (in-list '(1e39 scale))])
          (check-not-exn (lambda () (apply-svc (struct-copy svc-result p [gamma g]) G))))
        (check-refused
         (format "~a: support-vectors: expected none for kernel 4" who)
         (lambda () (apply-svc (struct-copy svc-result p [support-vectors (on-matrix rows dt)]) G)))
        (when (eq? dt 'float32)
          (check-refused (format "~a: X: the kernel rows can overflow float32 (bound " who)
                         (lambda () (apply-svc p (on-matrix (gram-scaled gram 1e36) dt)))))))))
