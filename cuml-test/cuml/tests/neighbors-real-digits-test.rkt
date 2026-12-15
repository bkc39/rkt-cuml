#lang racket/base

(require (only-in cuml table->device-matrix)
         (only-in datasets/core load-dataset-table)
         (only-in raft device-matrix->list*)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-laws.rkt" check-digits-integer check-digits-self)
         (only-in "private/neighbors-twin-data.rkt" check-cuml-twins check-sklearn-twins twin)
         (only-in "private/python-env.rkt" test-twin))

(define digits
  (map (lambda (row) (map exact->inexact row))
       (device-matrix->list* (table->device-matrix (load-dataset-table 'digits)
                                                   #:columns (for/list ([i (in-range 64)])
                                                               (format "pixel-~a-~a"
                                                                       (quotient i 8)
                                                                       (remainder i 8)))
                                                   #:dtype 'float64))))

(define queries (for/list ([row (in-list digits)] [i (in-naturals)] #:when (zero? (modulo i 9))) row))

(test-gpu "digits are integer: Z, and S1–S4 on all 1797 rows"
  (check-digits-integer digits queries)
  (check-digits-self digits))

(test-twin "digits against Python cuML, queries and self mode"
  (check-cuml-twins
   (append (for*/list ([metric (in-list '(euclidean sqeuclidean manhattan chebyshev cosine
                                          correlation canberra inner-product))]
                       [k (in-list '(1 5 10))])
             (twin (format "digits ~a k ~a" metric k) digits queries metric 2 k 'float64))
           (for*/list ([metric (in-list '(euclidean manhattan cosine))]
                       [k (in-list '(1 5 10))])
             (twin (format "digits self ~a k ~a" metric k) digits #f metric 2 k 'float64)))))

(test-twin "digits against sklearn within ε"
  (check-sklearn-twins
   (for/list ([metric (in-list '(euclidean manhattan chebyshev cosine))])
     (twin (format "digits ~a" metric) digits queries metric 2 10 'float64))))
