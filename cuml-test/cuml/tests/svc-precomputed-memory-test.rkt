#lang racket/base

(require (only-in cuml/svm svc-decision-function svc-fit svc-predict)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/linear-refusal-rows.rkt" with-cell)
         (only-in "private/process-memory.rkt" test-fit-memory)
         (only-in "private/svm-data.rkt" dyadic-blobs)
         (only-in "private/svm-precomputed.rkt" linear-gram))

(define (setup)
  (define-values (rows labels) (dyadic-blobs 1000 6 41))
  (define G (on-matrix (linear-gram rows) 'float32))
  (define-values (small-rows small-labels) (dyadic-blobs 40 3 17))
  (define small (linear-gram small-rows))
  (define asymmetric (on-matrix (with-cell small 0 1 (+ 1.0 (list-ref (car small) 1))) 'float32))
  (values (lambda ()
            (define r (svc-fit G labels #:kernel 'precomputed))
            (svc-decision-function r G)
            (svc-predict r G))
          (list (list #rx"^svc-fit: X: element \\(0, 1\\) is "
                      (lambda () (svc-fit asymmetric small-labels #:kernel 'precomputed))))))

(define fit-and-apply-buffers 6)

(define encoded-codes 1)

(test-fit-memory "svc precomputed"
                 #:rounds 100
                 #:sample-every 10
                 #:setup setup
                 #:buffers-per-round fit-and-apply-buffers
                 #:buffers-per-refusal encoded-codes)
