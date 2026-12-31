#lang racket/base

(require (only-in racket/list remove-duplicates)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-false test-case)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/forest-referee.rkt" host-forest)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/random-forest-data.rkt"
                  check-one-forest
                  fit-problem
                  fitted-parts
                  grid-problem
                  grown-of
                  repeat-by-counts
                  result->host-forest
                  some-counts)
         (only-in "private/random-forest-regression-data.rkt"
                  criteria
                  fit-regression
                  grid-regression
                  regression
                  regression-targets)
         (only-in "private/random-forest-schedules.rkt" check-threads))

(define rows 200)

(test-gpu "another seed is another forest, and the default seed is 0"
  (define p (grid-regression rows 1))
  (define (grow . options)
    (grown-of (fit-regression p 'float32 (apply hasheq 'n-estimators 5 options))))
  (check-one-forest (list (grow) (grow 'random-state 0)))
  (check-equal? (length (remove-duplicates (for/list ([seed (in-list (list 0 1 (expt 2 32)))])
                                             (grow 'random-state seed))))
                3))

(test-gpu "a regressor and a classifier that fit at once get the forests that they get in turn"
  (define (options resources)
    (hasheq 'n-estimators 8 'resources resources))
  (check-threads
   (list (lambda (resources) (fit-regression (grid-regression 400 1) 'float32 (options resources)))
         (lambda (resources) (fit-problem (grid-problem 400 3 1) 'float32 (options resources))))))

(define (repeated p counts)
  (match-define (regression features targets) p)
  (regression (repeat-by-counts features counts) (repeat-by-counts targets counts)))

(test-gpu "without bootstrap a whole weight is as many copies of its row"
  (for* ([dt (in-list dtypes)]
         [criterion (in-list criteria)]
         [seed (in-range 2)])
    (test-case (format "~a, ~a, seed ~a" dt criterion seed)
      (define p (grid-regression 120 seed))
      (define counts (some-counts 120 seed))
      (define options
        (hasheq 'n-estimators 4 'bootstrap #f 'n-bins 1024 'max-depth 5 'split-criterion criterion))
      (define weighted (fit-regression p dt options #:weights (map exact->inexact counts)))
      (define copied (fit-regression (repeated p counts) dt options))
      (define (without-counts r)
        (result->host-forest r #:without '(data-count)))
      (check-equal? (without-counts weighted) (without-counts copied)))))

(define (scaled-leaves f factor)
  (match-define (host-forest header trees) f)
  (host-forest
   header
   (for/list ([tree (in-list trees)])
     (hash-update tree 'leaf-value (lambda (leaves) (map (lambda (leaf) (* factor leaf)) leaves))))))

(test-gpu "targets a power of two as large grow the same trees, with leaves as much larger"
  (define p (grid-regression rows 2))
  (define (grow q dt)
    (fit-regression q dt (hasheq 'n-estimators 5)))
  (define (forest-of r)
    (result->host-forest r #:without '(gain)))
  (define (importances-of r)
    (define-values (_ importances) (fitted-parts r))
    importances)
  (for* ([dt (in-list dtypes)]
         [factor (in-list '(8.0 0.125))])
    (test-case (format "~a times ~a" factor dt)
      (define plain (grow p dt))
      (define scaled
        (grow
         (struct-copy regression p [targets (map (lambda (y) (* factor y)) (regression-targets p))])
         dt))
      (check-equal? (forest-of scaled) (scaled-leaves (forest-of plain) factor))
      (check-equal? (importances-of scaled) (importances-of plain)))))

(test-gpu "a max-features of 1 is one column a split, and of 1.0 is every column"
  (define p (grid-regression rows 4))
  (define (grow max-features)
    (grown-of (fit-regression p 'float32 (hasheq 'n-estimators 5 'max-features max-features))))
  (check-one-forest (list (grow 1.0) (grow #f) (grow 4)))
  (check-one-forest (list (grow 1) (grow 0.25)))
  (check-false (equal? (grow 1) (grow 1.0))))
