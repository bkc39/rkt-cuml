#lang racket/base

(require (only-in cuml/ensemble
                  forest-model-n-outputs
                  forest-model-predict-per-tree
                  random-forest-classifier-result
                  random-forest-regressor-result)
         (only-in racket/flonum flsingle)
         (only-in racket/list range)
         (only-in racket/match match match-define struct*)
         (only-in racket/math nan?)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft device-matrix->list* device-vector->list list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in threading ~>)
         (only-in "common-data.rkt" first-maximum)
         (only-in "metrics-data.rkt" exact-r2 r2-bound r2-gap)
         (only-in "random-forest-data.rkt"
                  dyadic-weights
                  fit-problem
                  grid-problem
                  problem-codes
                  problem-features)
         (only-in "random-forest-regression-data.rkt"
                  fit-regression
                  real-regression
                  regression
                  regression-features
                  regression-targets)
         (only-in "scores-data.rkt" r2))

(provide bags
         oob-of
         test-oob-answers)

(define rows 60)
(define seed-with-a-common-row 0)

;; Which rows each tree drew, a list for each tree. The draw depends only on the
;; options below, the weights and the number of rows. Every row here has a target
;; and a leaf of its own, so a tree has a row's target just where it drew the row.
(define (bags n options #:weights [weights #f])
  (define column (range n))
  (define targets
    (for/list ([i (in-list column)])
      (- i (quotient n 2.0))))
  (define features (map (lambda (i) (list (exact->inexact i))) column))
  (define drawing
    (for/fold ([kept (hasheq 'n-bins 1024)])
              ([key (in-list '(n-estimators max-samples random-state))]
               #:when (hash-has-key? options key))
      (hash-set kept key (hash-ref options key))))
  (match-define (struct* random-forest-regressor-result ([forest forest]))
    (fit-regression (regression features targets) 'float64 drawing #:weights weights))
  (define answers
    (~> features (list*->device-matrix #:dtype 'float64) (forest-model-predict-per-tree forest _)))
  (for/list ([tree (in-list (apply map list (device-matrix->list* answers)))])
    (map = tree targets)))

(define (oob-of r)
  (match r
    [(struct* random-forest-classifier-result ([oob-score score] [oob-decision-function means]))
     (values score (and means (device-matrix->list* means)))]
    [(struct* random-forest-regressor-result ([oob-score score] [oob-prediction means]))
     (values score (and means (map list (device-vector->list means))))]))

(define (forest-of r)
  (match-define (or (struct* random-forest-classifier-result ([forest forest]))
                    (struct* random-forest-regressor-result ([forest forest])))
    r)
  forest)

;; A list of outputs for each tree, of each row.
(define (tree-answers r features dt)
  (define forest (forest-of r))
  (define k (forest-model-n-outputs forest))
  (define answers (forest-model-predict-per-tree forest (list*->device-matrix features #:dtype dt)))
  (for/list ([row (in-list (device-matrix->list* answers))])
    (let split ([row row])
      (match row
        ['() '()]
        [_
         (define-values (tree others)
           (for/fold ([tree '()]
                      [others row]
                      #:result (values (reverse tree) others))
                     ([_ (in-range k)])
             (values (cons (car others) tree) (cdr others))))
         (cons tree (split others))]))))

(define (mean-of-undrawn answers drawn)
  (define left-out
    (for/list ([answer (in-list answers)]
               [drew? (in-list drawn)]
               #:unless drew?)
      answer))
  (match left-out
    ['() (map (lambda (_) +nan.0) (car answers))]
    [_
     (for/list ([column (in-list (apply map list left-out))])
       (/ (for/fold ([sum 0.0]) ([v (in-list column)])
            (+ sum v))
          (length left-out)))]))

(define (unanswered? row)
  (nan? (car row)))

(define (check-share score means codes)
  (define right
    (for/list ([row (in-list means)]
               [code (in-list codes)]
               #:unless (unanswered? row))
      (if (= (first-maximum row) code) 1 0)))
  (check-equal? score (exact->inexact (/ (apply + right) (length right)))))

(define (in-dtype v dt)
  (if (eq? dt 'float32)
      (flsingle v)
      v))

(define (check-r2 score means targets dt)
  (define-values (y answers)
    (for/lists (y answers #:result (values y answers))
               ([row (in-list means)] [target (in-list targets)] #:unless (unanswered? row))
               (values (in-dtype target dt) (car row))))
  (check-equal? score (r2 y answers #:dtype dt #:pred 'float64))
  (check-true (<= (r2-gap score (exact-r2 y answers)) r2-bound)))

(define (check-answers r features dt options weights check-score)
  (define-values (score means) (oob-of r))
  (define drawn (bags rows options #:weights weights))
  (define wanted
    (for/list ([answers (in-list (tree-answers r features dt))]
               [by-tree (in-list (apply map list drawn))])
      (mean-of-undrawn answers by-tree)))
  (check-equal? means wanted)
  (check-score score means))

(define classes 3)

(define (over-bags check)
  (for* ([trees (in-list '(3 25))]
         [share (in-list '(1.0 0.4))]
         [weigh (in-list (list #f dyadic-weights))]
         [layout (in-list '(row-major col-major))])
    (define options
      (hasheq 'n-estimators trees
              'max-samples share
              'random-state seed-with-a-common-row
              'n-streams 1
              'oob-score #t))
    (define weights (and weigh (weigh rows 5 #:zeros? #t)))
    (test-case (format "~a trees of ~a, ~a~a" trees share layout (if weigh ", weighted" ""))
      (check options weights layout))))

(define (test-oob-answers dt)
  (test-gpu "some row is in the sample of each of three trees"
    (define drawn (bags rows (hasheq 'n-estimators 3 'random-state seed-with-a-common-row)))
    (check-true (for/or ([marks (in-list (apply map list drawn))])
                  (andmap values marks))))
  (test-gpu (format "~a class shares are the undrawn trees' means, and their score its rows'" dt)
    (define p (grid-problem rows classes 4))
    (over-bags (lambda (options weights layout)
                 (check-answers (fit-problem p dt options #:weights weights #:layout layout)
                                (problem-features p)
                                dt
                                options
                                weights
                                (lambda (score means) (check-share score means (problem-codes p)))))))
  (test-gpu (format "~a predictions are the undrawn trees' means, and their score its rows' R2" dt)
    (define p (real-regression rows 4))
    (for ([criterion (in-list '(mse gamma))])
      (over-bags (lambda (options weights layout)
                   (check-answers (fit-regression p
                                                  dt
                                                  (hash-set options 'split-criterion criterion)
                                                  #:weights weights
                                                  #:layout layout)
                                  (regression-features p)
                                  dt
                                  options
                                  weights
                                  (lambda (score means)
                                    (check-r2 score means (regression-targets p) dt))))))))
