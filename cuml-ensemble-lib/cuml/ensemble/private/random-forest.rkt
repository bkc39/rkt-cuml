#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/hyperparameters define-codes)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in cuml/core/private/scalars
                  bounded-count/who
                  drawn-seed
                  flag/who
                  int32-max
                  narrowed/who
                  nonnegative-value/who)
         (only-in racket/match match match-define)
         (only-in racket/math exact-ceiling)
         (only-in raft device-matrix? device-vector? dtype shape)
         (only-in raft/unsafe deposit->list)
         (only-in "forest.rkt" forest-model-dtype forest-model-n-features))

(provide checked-importances/who
         checked-oob/who
         feature-shape/who
         forest-arguments/who
         oob-fields
         oob-flag/who)

(define no-limit -1)
(define most-bins 1024)
(define most-seed (sub1 (expt 2 64)))

(define-codes max-features-code [count 0] [ratio 1])

(define (share? v)
  (and (real? v) (< 0 v) (<= v 1)))

(define (row-count who key v rows #:least least)
  (cond
    [(exact-integer? v) (bounded-count/who who key v #:least least)]
    [(share? v) (max least (exact-ceiling (* v rows)))]
    [else
     (logic-error "~a: ~a: expected an exact integer of at least ~a, or a fraction in (0, 1], got ~e"
                  who
                  key
                  least
                  v)]))

(define (positive-share who key v)
  (narrowed/who who key (real->double-flonum v) 'float32 #:positive #t))

(define (max-features-mode who v columns)
  (define (by-ratio share)
    (list (max-features-code 'ratio) share))
  (define d (exact->inexact columns))
  (match v
    [#f (by-ratio 1.0)]
    ['sqrt (by-ratio (/ (sqrt d) d))]
    ['log2
     #:when (= columns 1)
     (logic-error "~a: max-features: 'log2 of 1 column is 0" who)]
    ['log2 (by-ratio (/ (log d 2) d))]
    [(? exact-integer?)
     (list (max-features-code 'count) (exact->inexact (bounded-count/who who 'max-features v)))]
    [(? share?) (by-ratio (positive-share who 'max-features v))]
    [_
     (logic-error
      (string-append "~a: max-features: expected 'sqrt, 'log2, #f, an exact integer of at least 1, "
                     "or a fraction in (0, 1], got ~e")
      who
      v)]))

(define (max-samples-value who v)
  (if (share? v)
      (positive-share who 'max-samples v)
      (logic-error "~a: max-samples: expected a fraction in (0, 1], got ~e" who v)))

(define (impurity-value who v)
  (define key 'min-impurity-decrease)
  (narrowed/who who key (nonnegative-value/who who key v) 'float32))

(define/who (feature-shape who X)
  (if (and (device-matrix? X) (memq (dtype X) '(float32 float64)))
      (shape X)
      (logic-error "~a: X: expected a device-matrix of float32 or float64, got ~e" who X)))

(define/who (checked-importances who forest importances)
  (define columns (forest-model-n-features forest))
  (define wanted (forest-model-dtype forest))
  (if (and (device-vector? importances)
           (eq? (dtype importances) wanted)
           (equal? (shape importances) (list columns)))
      importances
      (logic-error "~a: feature-importances: expected a device-vector of ~a ~a, got ~e"
                   who
                   columns
                   wanted
                   importances)))

(define/who (checked-oob who score key answers sound? expected)
  (cond
    [(not (or (not score) (flonum? score)))
     (logic-error "~a: oob-score: expected a flonum or #f, got ~e" who score)]
    [(and score (not sound?)) (logic-error "~a: ~a: expected ~a, got ~e" who key expected answers)]
    [(and answers (not score))
     (logic-error "~a: ~a: expected #f without an oob-score, got ~e" who key answers)]
    [else (values score answers)]))

(define/who (oob-flag who params)
  (define flag (flag/who who 'oob-score (hash-ref params 'oob-score)))
  (when (and (= flag 1) (not (hash-ref params 'bootstrap)))
    (logic-error "~a: oob-score: given without bootstrap" who))
  flag)

(define (oob-fields flag score out)
  (match flag
    [0 (list #f #f)]
    [1
     (match-define (list answers) (deposit->list out))
     (list score answers)]))

;; The arguments that end every random forest's fit job, from n-estimators on.
(define/who (forest-arguments who params rows columns)
  (define (ref key)
    (hash-ref params key))
  (define (count key #:least [least 1] #:most [most int32-max])
    (bounded-count/who who key (ref key) #:least least #:most most))
  (define (limit key #:least least)
    (if (ref key)
        (count key #:least least)
        no-limit))
  (define n-estimators (count 'n-estimators))
  (define max-depth (limit 'max-depth #:least 1))
  (define max-leaf-nodes (limit 'max-leaf-nodes #:least 2))
  (match-define (list mode max-features) (max-features-mode who (ref 'max-features) columns))
  (list n-estimators
        max-depth
        max-leaf-nodes
        mode
        max-features
        (count 'n-bins #:most most-bins)
        (row-count who 'min-samples-leaf (ref 'min-samples-leaf) rows #:least 1)
        (row-count who 'min-samples-split (ref 'min-samples-split) rows #:least 2)
        (impurity-value who (ref 'min-impurity-decrease))
        (flag/who who 'bootstrap (ref 'bootstrap))
        (max-samples-value who (ref 'max-samples))
        (if (ref 'random-state)
            (count 'random-state #:least 0 #:most most-seed)
            (drawn-seed))
        (count 'n-streams)
        (count 'max-batch-size)))
