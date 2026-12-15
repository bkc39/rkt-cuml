#lang racket/base

(require (only-in cuml nearest-neighbors nearest-neighbors-model nearest-neighbors?)
         (only-in cuml/estimator
                  estimator-params
                  estimator-set-params
                  fit
                  fitted?
                  kneighbors
                  neighbors?)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-result-X)
         (only-in rackunit check-equal? check-false check-true test-case)
         (only-in raft device-matrix->list* list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/linear-data.rkt" dtypes))

(define rows
  (for/list ([i (in-range 30)])
    (list (* 0.5 (modulo (* 7 i) 13)) (* 0.25 (modulo (* 5 i) 11)) (* 0.125 (modulo (* 3 i) 17)))))

(define (listed D I)
  (list (device-matrix->list* D) (device-matrix->list* I)))

(test-case "parameters round-trip and print"
  (define e (nearest-neighbors #:n-neighbors 3 #:metric 'minkowski #:p 3))
  (check-true (nearest-neighbors? e))
  (check-true (neighbors? e))
  (check-false (fitted? e))
  (check-equal? (hash-ref (estimator-params e) 'n-neighbors) 3)
  (check-equal? (hash-ref (estimator-params e) 'p) 3)
  (check-equal? (estimator-params (estimator-set-params e (estimator-params e))) (estimator-params e))
  (check-equal? (hash-ref (estimator-params (estimator-set-params e (hash 'metric 'cosine))) 'metric)
                'cosine)
  (check-equal? (format "~v" (nearest-neighbors #:n-neighbors 3)) "#<nearest-neighbors #:n-neighbors 3>")
  (check-equal? (format "~v" (nearest-neighbors)) "#<nearest-neighbors>"))

(test-gpu "fit and kneighbors equal the procedures, with and without X"
  (for ([dt (in-list dtypes)])
    (test-case (format "~a" dt)
      (define X (list*->device-matrix rows #:dtype dt))
      (define Q (list*->device-matrix (list (car rows) '(1.0 1.0 1.0)) #:dtype dt))
      (define e (fit (nearest-neighbors #:n-neighbors 4 #:metric 'manhattan) X '(ignored)))
      (define r (nearest-neighbors-fit X #:n-neighbors 4 #:metric 'manhattan))
      (check-true (fitted? e))
      (check-equal? (device-matrix->list* (nearest-neighbors-result-X (nearest-neighbors-model e)))
                    (device-matrix->list* (nearest-neighbors-result-X r)))
      (check-equal? (call-with-values (lambda () (kneighbors e Q)) listed)
                    (call-with-values (lambda () (nearest-neighbors-kneighbors r Q)) listed))
      (check-equal? (call-with-values (lambda () (kneighbors e)) listed)
                    (call-with-values (lambda () (nearest-neighbors-kneighbors r)) listed))
      (check-equal? (call-with-values (lambda () (kneighbors e Q #:n-neighbors 2)) listed)
                    (call-with-values (lambda () (nearest-neighbors-kneighbors r Q #:n-neighbors 2))
                                      listed))
      (check-equal? (call-with-values (lambda () (kneighbors e #:n-neighbors 2)) listed)
                    (call-with-values (lambda () (nearest-neighbors-kneighbors r #:n-neighbors 2))
                                      listed)))))

(test-gpu "the estimator refuses a sample weight, an unfitted search, and names the generic"
  (define X (list*->device-matrix rows #:dtype 'float32))
  (check-cuml-error 'logic
                    "fit: nearest-neighbors takes no sample-weight"
                    (lambda () (fit (nearest-neighbors) X #:sample-weight X)))
  (check-cuml-error 'logic
                    "kneighbors: nearest-neighbors is not fitted"
                    (lambda () (kneighbors (nearest-neighbors) X)))
  (check-cuml-error 'logic
                    "kneighbors: n-neighbors: expected at most 29 (the fitted rows less one, without X), got 30"
                    (lambda () (kneighbors (fit (nearest-neighbors) X) #:n-neighbors 30)))
  (check-cuml-error 'logic
                    "fit: metric: 'l2 is spelled 'euclidean here"
                    (lambda () (fit (nearest-neighbors #:metric 'l2) X))))
