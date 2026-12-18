#lang racket/base

(require (only-in racket/sequence in-slice sequence->list)
         (only-in raft csr-data csr-indices csr-indptr device-vector->list))

(provide graph-parts
         graph-rows
         stepped-indptr)

(define (graph-parts G)
  (values (device-vector->list (csr-indptr G))
          (device-vector->list (csr-indices G))
          (device-vector->list (csr-data G))))

(define (graph-rows k entries)
  (sequence->list (in-slice k entries)))

(define (stepped-indptr m k)
  (for/list ([i (in-range (add1 m))])
    (* i k)))
