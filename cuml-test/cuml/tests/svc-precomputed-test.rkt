#lang racket/base

(require (only-in cuml/svm svc-fit svc-result-n-features-in)
         (only-in racket/list first)
         (only-in rackunit check-equal? test-case)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/linear-data.rkt" dtypes law-case on-matrix)
         (only-in "private/svm-data.rkt" dyadic-blobs gram-case kernels precomputed-cases)
         (only-in "private/svm-oracle.rkt" cases-of check-cases)
         (only-in "private/svm-precomputed.rkt"
                  check-determinism
                  check-gram-exact
                  check-linear-identity
                  check-shape-laws))

(define (linear-cases)
  (cases-of (precomputed-cases) #:sources '(linear)))

(define-values (big-rows big-labels) (dyadic-blobs 2000 10 6))

(define (big dt)
  (gram-case (format "blobs 2000x10 seed 6 ~a" dt) big-rows big-labels dt))

(define (first-of dt source)
  (first (cases-of (precomputed-cases) #:dtypes (list dt) #:sources (list source))))

(test-gpu "G0: the linear Grams of the grid's dyadic rows are exact in both dtypes"
  (check-cases (cons (big 'float32) (cases-of (linear-cases) #:dtypes '(float32))) check-gram-exact))

(test-gpu "G1: 'precomputed on an exact linear Gram is the 'linear fit, bit for bit"
  (check-cases (append (linear-cases) (map big dtypes)) check-linear-identity))

(test-gpu "H1-H5: no support vectors or gamma, n columns, X untouched, kernel rows checked"
  (check-cases (for/list ([dt (in-list dtypes)])
                 (first-of dt 'linear))
               (lambda (c) (check-shape-laws c 'svc-decision-function))))

(test-gpu "H2: every other kernel's fit records d columns"
  (define-values (rows labels) (dyadic-blobs 40 3 17))
  (for ([kernel (in-list kernels)])
    (test-case (format "~a" kernel)
      (law-case "H2"
        (check-equal? (svc-result-n-features-in (svc-fit (on-matrix rows 'float32) labels #:kernel kernel))
                      3)))))

(test-gpu "D1, D2: precomputed fits repeat bitwise, and across caches of 1024 and 4096 MiB"
  (check-cases (for/list ([dt (in-list dtypes)])
                 (first-of dt 'rbf))
               check-determinism))
