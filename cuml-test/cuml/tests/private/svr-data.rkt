#lang racket/base

(require (only-in cuml/svm
                  svr-fit
                  svr-result-coef0
                  svr-result-degree
                  svr-result-dual-coef
                  svr-result-gamma
                  svr-result-intercept
                  svr-result-kernel
                  svr-result-n-iter
                  svr-result-n-support
                  svr-result-support
                  svr-result-support-vectors)
         (only-in racket/list first)
         (only-in racket/match match-define)
         (only-in racket/math exact-floor)
         (only-in raft device-matrix->list* device-vector->list)
         (only-in "blob-data.rkt" normal-source uniform-source)
         (only-in "common-data.rkt" on-vector)
         (only-in "linear-data.rkt" dtypes on-matrix)
         (only-in "svm-data.rkt" dyadic kernels svm-fit))

(provide (struct-out svr-case)
         case-fit
         dyadic-regression
         svr-kkt-cases
         svr-result->svm-fit
         svr-weighted-cases)

(struct svr-case (name X y w C epsilon kernel dtype gamma))

(define (dyadic-regression n d seed)
  (define next (normal-source seed))
  (define direction
    (for/list ([_ (in-range d)])
      (next)))
  (for/lists (rows targets #:result (values rows targets))
             ([_ (in-range n)])
             (define row
               (for/list ([_ (in-range d)])
                 (dyadic (next))))
             (define wave (sin (for/sum ([x (in-list row)] [w (in-list direction)]) (* x w))))
             (values row (dyadic (+ wave (/ (first row) 2) (* 0.3 (next)))))))

(define law-shapes '((120 3) (300 4)))
(define law-seeds '(1 2 3))
(define law-penalties '(1/10 1 10))
(define law-epsilons '(0 1/10 1/2))

(define (grid-cases weights-of epsilons tag)
  (for*/list ([dt (in-list dtypes)]
              [kernel (in-list kernels)]
              [shape (in-list law-shapes)]
              [seed (in-list law-seeds)]
              [C (in-list law-penalties)]
              [epsilon (in-list epsilons)])
    (match-define (list n d) shape)
    (define-values (X y) (dyadic-regression n d (+ seed (* 31 n))))
    (svr-case (format "~a ~a ~a ~ax~a seed ~a C ~a epsilon ~a" tag dt kernel n d seed C epsilon)
              X
              y
              (weights-of seed n)
              C
              epsilon
              kernel
              dt
              'scale)))

(define (svr-kkt-cases)
  (grid-cases (lambda (_seed _n) #f) law-epsilons "svr kkt"))

(define dyadic-weights #(0 1/2 1 2))

(define (svr-weighted-cases)
  (grid-cases (lambda (seed n)
                (define pick (uniform-source (+ seed 4049)))
                (for/list ([_ (in-range n)])
                  (vector-ref dyadic-weights (min 3 (exact-floor (* 4 (pick)))))))
              '(1/10)
              "svr weighted"))

(define (case-fit c #:tol [tol 1e-3] #:cache-size [cache-size 1024.0])
  (define dt (svr-case-dtype c))
  (svr-fit (on-matrix (svr-case-X c) dt)
           (on-vector (map exact->inexact (svr-case-y c)) dt)
           #:sample-weight (on-vector (and (svr-case-w c) (map exact->inexact (svr-case-w c))) dt)
           #:kernel (svr-case-kernel c)
           #:gamma (svr-case-gamma c)
           #:C (exact->inexact (svr-case-C c))
           #:epsilon (exact->inexact (svr-case-epsilon c))
           #:tol tol
           #:cache-size cache-size))

(define (svr-result->svm-fit r)
  (svm-fit (device-matrix->list* (svr-result-support-vectors r))
           (device-vector->list (svr-result-support r))
           (first (device-matrix->list* (svr-result-dual-coef r)))
           (first (device-vector->list (svr-result-intercept r)))
           #f
           (svr-result-n-support r)
           (svr-result-n-iter r)
           (svr-result-kernel r)
           (svr-result-gamma r)
           (svr-result-degree r)
           (svr-result-coef0 r)))
