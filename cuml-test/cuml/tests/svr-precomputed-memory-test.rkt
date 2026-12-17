#lang racket/base

(require (only-in cuml/svm svr-fit svr-predict)
         (only-in "private/common-data.rkt" on-vector)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/process-memory.rkt" test-fit-memory)
         (only-in "private/svm-data.rkt" dyadic-regression)
         (only-in "private/svm-precomputed.rkt" gram-asymmetric linear-gram))

(define (setup)
  (define-values (rows targets) (dyadic-regression 1000 6 41))
  (define G (on-matrix (linear-gram rows) 'float32))
  (define y (on-vector targets 'float32))
  (define-values (small-rows small-targets) (dyadic-regression 40 3 17))
  (define small (linear-gram small-rows))
  (define asymmetric (on-matrix (gram-asymmetric small) 'float32))
  (define small-y (on-vector small-targets 'float32))
  (values (lambda ()
            (define r (svr-fit G y #:kernel 'precomputed))
            (svr-predict r G))
          (list (list #rx"^svr-fit: X: element \\(0, 1\\) is "
                      (lambda () (svr-fit asymmetric small-y #:kernel 'precomputed))))))

(define support-dual-intercept 3)

(define predictions 1)

(test-fit-memory "svr precomputed"
                 #:rounds 100
                 #:sample-every 10
                 #:setup setup
                 #:buffers-per-round (+ support-dual-intercept predictions)
                 #:buffers-per-refusal 0)
