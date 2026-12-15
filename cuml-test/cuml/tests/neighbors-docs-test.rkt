#lang racket/base

(require (only-in cuml fit kneighbors nearest-neighbors)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-result-effective-metric
                  nearest-neighbors-result-effective-p)
         (only-in rackunit check-equal? check-true)
         (only-in raft device-matrix->list* list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/cuml-error.rkt" check-cuml-error))

(define (X)
  (list*->device-matrix '((0.0 0.0) (0.0 1.0) (1.0 0.0) (3.0 3.0) (3.0 4.0) (4.0 3.0))
                        #:dtype 'float64))

(define (Q)
  (list*->device-matrix '((0.5 0.5) (3.5 3.5)) #:dtype 'float64))

(define (within? groups I)
  (for/and ([row (in-list (device-matrix->list* I))]
            [group (in-list groups)])
    (and (= (length row) (length (remove-duplicates* row)))
         (for/and ([i (in-list row)])
           (and (memv i group) #t)))))

(define (remove-duplicates* xs)
  (for/fold ([seen '()] #:result (reverse seen)) ([x (in-list xs)])
    (if (memv x seen) seen (cons x seen))))

(test-gpu "the manual: fit, the effective metric and the alias refusal"
  (define nn (nearest-neighbors-fit (X) #:n-neighbors 2))
  (check-equal? (nearest-neighbors-result-effective-metric nn) 'euclidean)
  (define r1 (nearest-neighbors-fit (X) #:metric 'minkowski #:p 1))
  (check-equal? (nearest-neighbors-result-effective-metric r1) 'manhattan)
  (check-equal? (nearest-neighbors-result-effective-p r1) #f)
  (check-cuml-error 'logic
                    "nearest-neighbors-fit: metric: 'l2 is spelled 'euclidean here"
                    (lambda () (nearest-neighbors-fit (X) #:metric 'l2))))

(test-gpu "the manual: kneighbors with and without X, up to tie order"
  (define nn (nearest-neighbors-fit (X) #:n-neighbors 2))
  (define-values (D I) (nearest-neighbors-kneighbors nn (Q)))
  (check-equal? (device-matrix->list* D)
                (list (list 0.7071067690849304 0.7071067690849304)
                      (list 0.7071067690849304 0.7071067690849304)))
  (check-true (within? '((0 1 2) (3 4 5)) I))
  (define-values (D₀ I₀) (nearest-neighbors-kneighbors nn #:n-neighbors 1))
  (check-equal? (device-matrix->list* D₀) '((1.0) (1.0) (1.0) (1.0) (1.0) (1.0)))
  (check-true (within? '((1 2) (0) (0) (4 5) (3) (3)) I₀))
  (check-cuml-error
   'logic
   "nearest-neighbors-kneighbors: n-neighbors: expected at most 5 (the fitted rows less one, without X), got 6"
   (lambda () (nearest-neighbors-kneighbors nn #:n-neighbors 6))))

(test-gpu "the manual: the estimator"
  (define-values (D* I*) (kneighbors (fit (nearest-neighbors #:n-neighbors 2) (X)) (Q)))
  (check-equal? (length (device-matrix->list* D*)) 2)
  (check-true (within? '((0 1 2) (3 4 5)) I*)))
