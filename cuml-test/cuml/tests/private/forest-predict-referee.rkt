#lang racket/base

(require (only-in racket/list append*)
         (only-in racket/match match match-define)
         (only-in racket/math exact-truncate infinite? nan?)
         (only-in "forest-referee.rkt" host-forest op-codes))

(provide indexed
         leaf-values
         left?
         referee-average-factor
         referee-leaf-ids
         referee-leaf-values
         referee-output-leaves
         referee-per-tree
         referee-sums
         referee-transform)

(define operators
  (for/hasheqv ([(op code) (in-hash op-codes)])
    (values code (hash-ref (hasheq '< < '<= <= '> > '>= >=) op))))

(define (indexed tree)
  (for/hasheq ([(name field) (in-hash tree)])
    (values name
            (if (list? field)
                (list->vector field)
                field))))

(define (listed? tree node x)
  (define category (and (not (infinite? x)) (exact-truncate x)))
  (for/or ([i (in-range (vector-ref (hash-ref tree 'category-begin) node)
                        (vector-ref (hash-ref tree 'category-end) node))])
    (eqv? (vector-ref (hash-ref tree 'categories) i) category)))

;; nvForest drops the fraction of a value before it looks for its category.
(define (left? tree node x)
  (define (at name)
    (vector-ref (hash-ref tree name) node))
  (cond
    [(nan? x) (= (at 'default-left) 1)]
    [(= (at 'type) 2) (eq? (listed? tree node x) (= (at 'category-right) 0))]
    [else ((hash-ref operators (at 'op)) x (at 'threshold))]))

(define (leaf-of tree row)
  (let walk ([node 0])
    (define (at name)
      (vector-ref (hash-ref tree name) node))
    (cond
      [(= (at 'type) 0) node]
      [(left? tree node (vector-ref row (at 'feature))) (walk (at 'left))]
      [else (walk (at 'right))])))

(define (leaf-values tree node)
  (define (at name)
    (vector-ref (hash-ref tree name) node))
  (define start (at 'leaf-vector-begin))
  (define end (at 'leaf-vector-end))
  (if (= start end)
      (list (inexact->exact (at 'leaf-value)))
      (for/list ([i (in-range start end)])
        (inexact->exact (vector-ref (hash-ref tree 'leaf-vector) i)))))

(define (map-leaves f X of)
  (match-define (host-forest _ trees) f)
  (define walked (map indexed trees))
  (for/list ([row (in-list X)])
    (define xs (list->vector row))
    (for/list ([tree (in-list walked)])
      (of tree (leaf-of tree xs)))))

(define (referee-leaf-ids f X)
  (map-leaves f X (lambda (_ node) node)))

;; For each row, for each tree, its leaf's values.
(define (referee-leaf-values f X)
  (map-leaves f X leaf-values))

(define (referee-per-tree f X)
  (map append* (referee-leaf-values f X)))

(define (vector-leaves? header)
  (not (equal? (hash-ref header 'leaf-shape) '(1 1))))

(define (outputs-of header)
  (max (hash-ref header 'n-targets) (apply max (hash-ref header 'num-class))))

(define (referee-average-factor f)
  (match-define (host-forest (and header (hash-table ['averages averages] ['n-trees n-trees])) _) f)
  (cond
    [(zero? averages) 1]
    [(vector-leaves? header) n-trees]
    [else (/ n-trees (outputs-of header))]))

;; For each row, for each output, the leaf values that add up to it.
(define (referee-output-leaves f X)
  (match-define (host-forest header _) f)
  (define n-outputs (outputs-of header))
  (for/list ([leaves (in-list (referee-leaf-values f X))])
    (if (vector-leaves? header)
        (apply map list leaves)
        (for/list ([output (in-range n-outputs)])
          (for/list ([leaf (in-list leaves)]
                     [t (in-naturals)]
                     #:when (= (modulo t n-outputs) output))
            (car leaf))))))

(define (referee-sums f X)
  (match-define (host-forest header _) f)
  (define factor (referee-average-factor f))
  (define base-scores (map inexact->exact (hash-ref header 'base-scores)))
  (for/list ([row (in-list (referee-output-leaves f X))])
    (for/list ([leaves (in-list row)]
               [base (in-list base-scores)])
      (+ (/ (apply + leaves) factor) base))))

(define (softmax sums slack)
  (define most (apply max sums))
  (define powers
    (for/list ([v (in-list sums)])
      (exp (real->double-flonum (- v most)))))
  (define total (apply + powers))
  (for/list ([p (in-list powers)])
    (* (/ p total) (exp (real->double-flonum (* 2 slack))))))

;; The forest's transform of a row of sums, each moved by slack: the least and
;; the most that it can be when each sum is within |slack| of its own.
(define (referee-transform f sums [slack 0])
  (match-define (host-forest (hash-table ['postprocessor name] ['sigmoid-alpha alpha]) _) f)
  (match name
    ["softmax" (softmax sums slack)]
    ["sigmoid"
     (for/list ([v (in-list sums)])
       (/ 1.0 (+ 1.0 (exp (real->double-flonum (* -1 alpha (+ v slack)))))))]
    [(or "identity" "identity_multiclass")
     (for/list ([v (in-list sums)])
       (+ v slack))]))
