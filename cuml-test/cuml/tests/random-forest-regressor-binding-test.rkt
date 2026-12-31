#lang racket/base

(require (only-in cuml/ensemble random-forest-regressor-params)
         (only-in cuml/ensemble/private/native cuml-ensemble-random-forest-regressor-fit-job)
         (only-in cuml/ensemble/private/random-forest forest-arguments/who)
         (only-in racket/list make-list)
         (only-in racket/match match-define)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" on-vector)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/random-forest-arguments.rkt"
                  argument-names
                  argument-refusals
                  changed-arguments
                  check-argument-refusals
                  run-fit-job)
         (only-in "private/random-forest-regression-data.rkt" grid-regression regression))

(define rows 40)
(define columns 4)
(define mse 2)

(define names (cons 'oob-score argument-names))

(define sound (list* 0 mse (forest-arguments/who 'fit (random-forest-regressor-params) rows columns)))

(define ((run-fit #:weights [weights #f]) changes)
  (match-define (regression features targets) (grid-regression rows 1))
  (run-fit-job
   cuml-ensemble-random-forest-regressor-fit-job
   (list (on-matrix features 'float32) (on-vector targets 'float32) (on-vector weights 'float32))
   (changed-arguments names sound changes)))

(define criterion-refusals
  '(["split-criterion: unknown code 1" (split-criterion . 1)] ["split-criterion: unknown code 6"
                                                               (split-criterion . 6)]))

(test-gpu "each argument of the fit job is the shim's argument of its name"
  (check-argument-refusals (append criterion-refusals argument-refusals) (run-fit))
  (check-argument-refusals '(["sample-weight: element 0: expected at least 0, got -1"])
                           (run-fit #:weights (cons -1.0 (make-list (sub1 rows) 1.0)))))
