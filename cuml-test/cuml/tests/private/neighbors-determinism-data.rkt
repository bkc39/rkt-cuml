#lang racket/base

(require (only-in racket/match match match* match-define)
         (only-in racket/port with-input-from-string)
         (only-in rackunit check-equal? check-true test-case)
         (only-in "common-data.rkt" seeded)
         (only-in "neighbors-data.rkt" grid-rows searched uniform-rows)
         (only-in "neighbors-oracle.rkt" tie-equal?)
         (only-in "neighbors-radius-oracle.rkt" graph-lists radius-searched)
         (only-in "program.rkt" run-program))

(provide check-determinism
         configs
         run-configs)

(define configs
  '((uniform euclidean 10) (uniform manhattan 100)
                           (uniform cosine 10)
                           (uniform inner-product 100)
                           (grid euclidean 10)
                           (grid euclidean 100)
                           (uniform euclidean 1000)
                           (uniform manhattan 1000)))

(define (rows-of kind d)
  (seeded 11
          (lambda ()
            (case kind
              [(uniform) (values (uniform-rows 2000 d) (uniform-rows 40 d))]
              [(grid) (values (grid-rows 2000 d) (grid-rows 40 d))]))))

(define radius-configs
  '((uniform 2 0.05 query connectivity) (grid 3 1.0 query distance) (uniform 3 0.2 self distance)))

(define (run-configs)
  (append (for/list ([c (in-list configs)])
            (match-define (list kind metric k) c)
            (define-values (X Q) (rows-of kind 8))
            (define-values (D I) (searched X metric k #:query Q))
            (list 'knn c D I))
          (for/list ([c (in-list radius-configs)])
            (match-define (list kind d radius how mode) c)
            (define-values (X Q) (rows-of kind d))
            (list 'graph c (graph-lists (radius-searched X (and (eq? how 'query) Q) radius mode))))))

(define program
  '(module program racket/base
     (require (only-in cuml/tests/private/neighbors-determinism-data run-configs))
     (write (run-configs))))

(define (in-fresh-process)
  (match (run-program program)
    [(list 0 output _) (with-input-from-string output read)]
    [(list status _ errors) (error 'in-fresh-process "exit ~a: ~a" status errors)]))

(define (bitwise-indices? c)
  (match c
    [(list 'uniform _ k) (<= k 100)]
    [_ #f]))

(define (check-agrees mine theirs)
  (match* (mine theirs)
    [((list 'knn c D I) (list 'knn c D* I*))
     (check-equal? D* D)
     (if (bitwise-indices? c)
         (check-equal? I* I)
         (check-true (tie-equal? D I D* I*)))]
    [((list 'graph c graph) (list 'graph c graph*)) (check-equal? graph* graph)]))

(define (check-determinism)
  (define runs
    (append (for/list ([_ (in-range 3)])
              (run-configs))
            (for/list ([_ (in-range 2)])
              (in-fresh-process))))
  (match-define (cons first-run others) runs)
  (for* ([(run r) (in-parallel others (in-naturals 1))]
         [(mine theirs) (in-parallel first-run run)])
    (match-define (list* _ c _) mine)
    (test-case (format "run ~a ~a" r c)
      (check-agrees mine theirs))))
