#lang racket/base

(require (only-in cuml table->device-matrix)
         (only-in datasets/core load-dataset-table)
         (only-in raft device-matrix->list*))

(provide digits
         queries)

(define digits
  (map (lambda (row) (map exact->inexact row))
       (device-matrix->list* (table->device-matrix (load-dataset-table 'digits)
                                                   #:columns (for/list ([i (in-range 64)])
                                                               (format "pixel-~a-~a"
                                                                       (quotient i 8)
                                                                       (remainder i 8)))
                                                   #:dtype 'float64))))

(define queries (for/list ([row (in-list digits)] [i (in-naturals)] #:when (zero? (modulo i 9))) row))
