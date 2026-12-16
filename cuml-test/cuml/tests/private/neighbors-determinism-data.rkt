#lang racket/base

(require (only-in racket/match match match-define)
         (only-in racket/port with-input-from-string)
         (only-in rackunit check-equal? check-true test-case)
         (only-in "neighbors-data.rkt" grid-rows seeded searched uniform-rows)
         (only-in "neighbors-oracle.rkt" tie-equal?)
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

(define (rows-of kind)
  (seeded 11
          (lambda ()
            (case kind
              [(uniform) (values (uniform-rows 2000 8) (uniform-rows 40 8))]
              [(grid) (values (grid-rows 2000 8) (grid-rows 40 8))]))))

(define (run-configs)
  (for/list ([c (in-list configs)])
    (match c
      [(list kind metric k)
       (define-values (X Q) (rows-of kind))
       (define-values (D I) (searched X metric k #:query Q))
       (list D I)])))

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

(define (check-determinism)
  (define runs
    (append (for/list ([_ (in-range 3)])
              (run-configs))
            (for/list ([_ (in-range 2)])
              (in-fresh-process))))
  (define first-run (car runs))
  (for ([run (in-list (cdr runs))]
        [r (in-naturals 1)])
    (for ([c (in-list configs)]
          [mine (in-list first-run)]
          [theirs (in-list run)])
      (test-case (format "run ~a ~a" r c)
        (match-define (list D I) mine)
        (match-define (list D* I*) theirs)
        (check-equal? D* D)
        (if (bitwise-indices? c)
            (check-equal? I* I)
            (check-true (tie-equal? D I D* I*)))))))
