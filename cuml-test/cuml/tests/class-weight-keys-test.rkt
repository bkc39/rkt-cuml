#lang racket/base

(require (only-in cuml/core/private/labels class-weights/who y-kind/who)
         (only-in rackunit check-equal? test-case))

(define (key-reads classes hash-of)
  (define reads 0)
  (define (read! _table key)
    (set! reads (add1 reads))
    key)
  (define counted
    (chaperone-hash (hash-of (for/list ([c (in-list classes)])
                               (cons c 2.0)))
                    (lambda (table key) (values (read! table key) (lambda (_table _key v) v)))
                    (lambda (_table key v) (values key v))
                    read!
                    read!))
  (define weights (class-weights/who 'fit (y-kind/who 'fit classes) classes counted))
  (check-equal? weights (map (lambda (_) 2.0) classes))
  reads)

(define (labels-of n label)
  (sort (build-list n label) (if (eq? label number->string) string<? <)))

(for ([label (in-list (list values exact->inexact number->string))])
  (test-case (format "a class-weight hash is read a fixed number of times for each class, ~a"
                     (object-name label))
    (define (reads n)
      (key-reads (labels-of n label) make-immutable-hash))
    (check-equal? (reads 400) (* 40 (reads 10)))))
