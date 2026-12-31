#lang racket/base

(require (only-in cuml/ensemble
                  forest-model->bytes
                  random-forest-classifier-fit
                  random-forest-classifier-result
                  random-forest-regressor-result)
         (only-in racket/list append* make-list remove-duplicates shuffle)
         (only-in racket/match match-define struct*)
         (only-in rackunit check-equal?)
         (only-in raft device-vector->list list*->device-matrix)
         (only-in threading ~>)
         (only-in "common-data.rkt" on-vector seeded)
         (only-in "estimator-data.rkt" apply-options hash-remove*)
         (only-in "forest-referee.rkt" bytes->host-forest host-forest))

(provide (struct-out grown)
         (struct-out problem)
         check-one-forest
         class-counts
         distinct-problem
         dyadic-weights
         fit-problem
         fitted-parts
         grid-problem
         grown-of
         problem-rows
         real-weights
         repeat-each
         result->host-forest
         some-counts
         wide-columns
         wide-problem)

(struct problem (features codes n-classes) #:transparent)

(define columns 4)
(define levels 24)

(define class-counts '(2 3 10))

(define (problem-rows p)
  (length (problem-codes p)))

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

(define wide-columns 22)

(define (wide-problem n)
  (define p (grid-problem n 3 2))
  (define features
    (for/list ([row (in-list (problem-features p))]
               [i (in-naturals 1)])
      (append row
              (for/list ([j (in-range columns wide-columns)])
                (/ (modulo (* i (sub1 j)) 29) 8.0)))))
  (struct-copy problem p [features features]))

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

(define (real-weights n)
  (for/list ([i (in-range n)])
    (/ 1.0 (+ 1 (modulo (* 7 i) 11)))))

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

(struct grown (bytes importances) #:transparent)

;; Of either forest's result, its forest and its importances.
(define (fitted-parts r)
  (match-define (or (struct* random-forest-classifier-result
                             ([forest forest] [feature-importances importances]))
                    (struct* random-forest-regressor-result
                             ([forest forest] [feature-importances importances])))
    r)
  (values forest (device-vector->list importances)))

(define (grown-of r)
  (define-values (forest importances) (fitted-parts r))
  (grown (forest-model->bytes forest) importances))

(define (check-one-forest forests)
  (check-equal? (length (remove-duplicates forests)) 1))

;; The forest of a result, but for the fields of its trees that without names.
(define (result->host-forest r #:without [without '()])
  (match-define (host-forest header trees) (~> r grown-of grown-bytes bytes->host-forest))
  (host-forest header
               (for/list ([tree (in-list trees)])
                 (hash-remove* tree without))))

(define (repeat-each xs counts)
  (append* (for/list ([x (in-list xs)]
                      [n (in-list counts)])
             (make-list n x))))

(define (some-counts n seed)
  (for/list ([i (in-range n)])
    (add1 (modulo (* 5 (+ i seed)) 7))))
