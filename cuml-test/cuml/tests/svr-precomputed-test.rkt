#lang racket/base

(require (only-in cuml/svm svr-fit svr-result-n-features-in svr-result-n-support)
         (only-in racket/list first)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft list->device-vector)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/linear-data.rkt" dtypes law-case on-matrix)
         (only-in "private/svm-data.rkt"
                  check-refused
                  dyadic-regression
                  fit-tol
                  gram-case
                  kernels
                  svm-case-X
                  svr-precomputed-cases)
         (only-in "private/svm-oracle.rkt" cases-of check-cases narrow narrowed)
         (only-in "private/svm-precomputed.rkt"
                  check-determinism
                  check-gram-exact
                  check-linear-identity
                  check-shape-laws)
         (only-in "private/svr-oracle.rkt" initial-gap span-epsilon))

(define (linear-cases)
  (cases-of (svr-precomputed-cases) #:sources '(linear)))

(define-values (big-rows big-targets) (dyadic-regression 2000 10 6))

(define (big dt)
  (gram-case (format "regression 2000x10 seed 6 ~a" dt) big-rows big-targets dt #:epsilon 1/10))

(define (first-of dt source)
  (first (cases-of (svr-precomputed-cases) #:dtypes (list dt) #:sources (list source))))

(test-gpu "G0: the linear Grams of the grid's dyadic rows are exact in both dtypes"
  (check-cases (cons (big 'float32) (cases-of (linear-cases) #:dtypes '(float32))) check-gram-exact))

(test-gpu "G2: 'precomputed on an exact linear Gram is the 'linear fit, bit for bit"
  (check-cases (append (linear-cases) (map big dtypes)) check-linear-identity))

(test-gpu "H1-H5: no support vectors or gamma, n columns, X untouched, kernel rows checked"
  (check-cases (for/list ([dt (in-list dtypes)])
                 (first-of dt 'linear))
               (lambda (c) (check-shape-laws c 'svr-predict))))

(test-gpu "H2: every other kernel's fit records d columns"
  (define-values (rows targets) (dyadic-regression 40 3 17))
  (for ([kernel (in-list kernels)])
    (test-case (format "~a" kernel)
      (law-case "H2"
        (check-equal? (svr-result-n-features-in
                       (svr-fit (on-matrix rows 'float32)
                                (list->device-vector (narrowed 'float32 targets) #:dtype 'float32)
                                #:kernel kernel))
                      3)))))

(test-gpu "D1, D2: precomputed fits repeat bitwise, and across caches of 1024 and 4096 MiB"
  (check-cases (for/list ([dt (in-list dtypes)])
                 (first-of dt 'rbf))
               check-determinism))

(define no-support
  "svr-fit: y: the targets of positive weight span less than 2·epsilon + tol, so the fit has no support vectors; lower #:epsilon or #:tol")

(test-gpu "Z: a precomputed fit is refused exactly when the initial gap is below tol"
  (for* ([dt (in-list dtypes)]
         [seed (in-range 1 7)])
    (define-values (X y) (dyadic-regression 60 3 seed))
    (define ys (narrowed dt y))
    (define G (on-matrix (svm-case-X (gram-case "z" X ys dt #:epsilon 1/10)) dt))
    (test-case (format "~a seed ~a" dt seed)
      (for ([k (in-range -4 5)])
        (define ε (span-epsilon dt ys fit-tol k))
        (define (fit)
          (svr-fit G
                   (list->device-vector ys #:dtype dt)
                   #:kernel 'precomputed
                   #:epsilon ε
                   #:tol fit-tol))
        (law-case "Z"
          (if (< (initial-gap dt ys ε) (narrow dt fit-tol))
              (check-refused no-support fit)
              (check-true (positive? (svr-result-n-support (fit))))))))))
