#lang racket/base

(require (only-in math/bigfloat bf bf* bf-precision bflog bflog2 bigfloat->rational)
         (only-in racket/list partition range rest)
         (only-in racket/match match match-define)
         (only-in racket/vector vector-copy)
         (only-in "common-data.rkt" columns-of)
         (only-in "forest-predict-referee.rkt" indexed left?)
         (only-in "forest-referee.rkt" host-forest))

(provide (struct-out visit)
         best-gain
         exact-log
         split-rows
         split-visit?
         tally
         tree-visits
         visit-gain
         visit-share)

;; A node of a tree and the numbers of the rows that reach it: rows, and at a
;; split those that go left and right.
(struct visit (tree id depth rows left right))

(define (split-visit? v)
  (and (visit-left v) #t))

;; A root that splits all of rows so.
(define (split-rows rows feature threshold)
  (define column (list->vector (list-ref (columns-of rows) feature)))
  (define all (range (length rows)))
  (define-values (left right) (partition (lambda (i) (<= (vector-ref column i) threshold)) all))
  (visit #f 0 0 all left right))

(define (visit-share v name)
  (vector-ref (hash-ref (visit-tree v) name) (visit-id v)))

;; For each tree of f, its nodes as the rows of X reach them.
(define (tree-visits f X)
  (define rows (list->vector (map list->vector X)))
  (match-define (host-forest _ trees) f)
  (for/list ([tree (in-list trees)])
    (visits-of (indexed tree) rows)))

(define (visits-of tree X)
  (define (at name node)
    (vector-ref (hash-ref tree name) node))
  (let walk ([node 0]
             [depth 0]
             [rows (build-list (vector-length X) values)])
    (define (goes-left? i)
      (left? tree node (vector-ref (vector-ref X i) (at 'feature node))))
    (cond
      [(zero? (at 'type node)) (list (visit tree node depth rows #f #f))]
      [else
       (define left (filter goes-left? rows))
       (define right (remq* left rows))
       (cons (visit tree node depth rows left right)
             (append (walk (at 'left node) (add1 depth) left)
                     (walk (at 'right node) (add1 depth) right)))])))

;; How many of rows are of each of k classes.
(define (tally rows codes k)
  (define counts (make-vector k 0))
  (for ([i (in-list rows)])
    (define c (vector-ref codes i))
    (vector-set! counts c (add1 (vector-ref counts c))))
  counts)

(define (exact-log q)
  (parameterize ([bf-precision 160])
    (bigfloat->rational (bflog (bf q)))))

(define (total counts)
  (for/sum ([c (in-vector counts)]) c))

;; n times the impurity of n rows.
(define (gini counts)
  (define n (total counts))
  (- n (/ (for/sum ([c (in-vector counts)]) (* c c)) n)))

(define n·log₂n
  (let ([known (make-hasheqv '((0 . 0)))])
    (lambda (n)
      (hash-ref! known
                 n
                 (lambda ()
                   (parameterize ([bf-precision 192])
                     (bigfloat->rational (bf* (bf n) (bflog2 (bf n))))))))))

(define (entropy counts)
  (- (n·log₂n (total counts)) (for/sum ([c (in-vector counts)]) (n·log₂n c))))

(define (gain criterion all left)
  (define impurity
    (match criterion
      ['gini gini]
      ['entropy entropy]))
  (define right
    (for/vector ([a (in-vector all)]
                 [l (in-vector left)])
      (- a l)))
  (/ (- (impurity all) (impurity left) (impurity right)) (total all)))

(define (visit-gain criterion v codes k)
  (gain criterion (tally (visit-rows v) codes k) (tally (visit-left v) codes k)))

;; The most that any threshold gains at v, or #f if none leaves least rows on
;; either side. columns holds a vector for each column of X.
(define (best-gain criterion v columns codes k #:least [least 1])
  (match-define (visit _ _ _ rows _ _) v)
  (define all (tally rows codes k))
  (define most (- (length rows) least))
  (define gains
    (for*/list ([column (in-list columns)]
                [left (in-list (left-tallies column rows codes k))]
                #:when (<= least (total left) most))
      (gain criterion all left)))
  (and (pair? gains) (apply max gains)))

;; The classes of the rows at or below each value of a column but its largest.
(define (left-tallies column rows codes k)
  (define (value i)
    (vector-ref column i))
  (define sorted (sort rows < #:key value))
  (define left (make-vector k 0))
  (for/list ([i (in-list sorted)]
             [next (in-list (rest sorted))]
             #:do [(define c (vector-ref codes i)) (vector-set! left c (add1 (vector-ref left c)))]
             #:unless (= (value i) (value next)))
    (vector-copy left)))
