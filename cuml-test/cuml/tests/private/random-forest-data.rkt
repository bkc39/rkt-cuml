#lang racket/base

(require (only-in cuml/ensemble
                  forest-model->bytes
                  random-forest-classifier-fit
                  random-forest-classifier-result-feature-importances
                  random-forest-classifier-result-forest)
         (only-in racket/list remove-duplicates shuffle)
         (only-in racket/match match-define)
         (only-in rackunit check-equal?)
         (only-in raft device-vector->list list*->device-matrix)
         (only-in "common-data.rkt" on-vector)
         (only-in "estimator-data.rkt" apply-options)
         (only-in "forest-referee.rkt" bytes->host-forest))

(provide (struct-out grown)
         (struct-out problem)
         check-one-forest
         class-counts
         distinct-problem
         dyadic-weights
         fit-problem
         grid-problem
         grown-of
         problem-rows
         result->host-forest)

(struct problem (features codes n-classes) #:transparent)

(define columns 4)
(define levels 24)

(define class-counts '(2 3 10))

(define (problem-rows p)
  (length (problem-codes p)))

(define (seeded seed make)
  (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
    (random-seed seed)
    (make)))

(define (eighths i)
  (/ i 8.0))

;; Values on a grid of eighths, so that columns tie, and classes that follow the
;; first two columns in three rows of four. Every class has a row.
(define (grid-problem n k seed)
  (seeded seed
          (lambda ()
            (define drawn
              (for/list ([_ (in-range n)])
                (for/list ([_ (in-range columns)])
                  (random levels))))
            (define codes
              (for/list ([row (in-list drawn)]
                         [i (in-naturals)])
                (match-define (list* a b _) row)
                (cond
                  [(< i k) i]
                  [(zero? (random 4)) (random k)]
                  [else (quotient (* k (+ a b)) (* 2 levels))])))
            (problem (for/list ([row (in-list drawn)])
                       (map eighths row))
                     codes
                     k))))

;; Its last column tells every row from the others.
(define (distinct-problem n k seed)
  (define p (grid-problem n k seed))
  (define order (seeded seed (lambda () (shuffle (build-list n values)))))
  (struct-copy problem
               p
               [features
                (for/list ([row (in-list (problem-features p))]
                           [i (in-list order)])
                  (append row (list (eighths i))))]))

;; Sums of them are exact in either dtype.
(define (dyadic-weights n seed #:zeros? [zeros? #f])
  (seeded seed
          (lambda ()
            (for/list ([_ (in-range n)])
              (eighths (+ (random 13) (if zeros? 0 1)))))))

(define (fit-problem p
                     dtype
                     [options (hasheq)]
                     #:labels [labels (problem-codes p)]
                     #:weights [weights #f]
                     #:layout [layout 'row-major])
  (apply-options random-forest-classifier-fit
                 (hash-set options 'sample-weight (on-vector weights dtype))
                 (list*->device-matrix (problem-features p) #:dtype dtype #:layout layout)
                 labels))

;; What two fits of one forest share.
(struct grown (bytes importances) #:transparent)

(define (grown-of r)
  (grown (forest-model->bytes (random-forest-classifier-result-forest r))
         (device-vector->list (random-forest-classifier-result-feature-importances r))))

(define (check-one-forest forests)
  (check-equal? (length (remove-duplicates forests)) 1))

(define (result->host-forest r)
  (bytes->host-forest (forest-model->bytes (random-forest-classifier-result-forest r))))
