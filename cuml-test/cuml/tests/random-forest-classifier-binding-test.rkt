#lang racket/base

(require (only-in cuml/ensemble random-forest-classifier-params)
         (only-in cuml/ensemble/private/native cuml-ensemble-random-forest-classifier-fit-job)
         (only-in cuml/ensemble/private/random-forest forest-arguments/who)
         (only-in racket/list rest)
         (only-in rackunit check-equal? test-case)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" on-vector)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/random-forest-arguments.rkt"
                  argument-names
                  argument-refusals
                  changed-arguments
                  check-argument-refusals
                  run-fit-job)
         (only-in "private/random-forest-data.rkt" grid-problem problem-codes problem-features))

(define rows 40)
(define columns 4)

(define names (list* 'oob-score 'n-classes 'balanced argument-names))

(define sound
  (list* 0 3 0 0 (forest-arguments/who 'fit (random-forest-classifier-params) rows columns)))

(define (run-fit changes #:class-weight [class-weight #f])
  (define p (grid-problem rows 3 1))
  (run-fit-job cuml-ensemble-random-forest-classifier-fit-job
               (list (on-matrix (problem-features p) 'float32)
                     (on-vector (problem-codes p) 'int32)
                     #f
                     (on-vector class-weight))
               (changed-arguments names sound changes)))

(define balanced-refusals
  '(["class-weight: expected none with balanced" (balanced . 1) (bootstrap . 0)]))

(test-gpu "each argument of the fit job is the shim's argument of its name"
  (check-argument-refusals (cons '["n-classes: expected at least 2, got 1" (n-classes . 1)]
                                 argument-refusals)
                           run-fit)
  (check-argument-refusals balanced-refusals
                           (lambda (changes) (run-fit changes #:class-weight '(1.0 2.0 4.0)))))

(define distinct
  (hasheq 'n-estimators 11
          'max-depth 12
          'max-leaf-nodes 13
          'max-features 3
          'n-bins 15
          'min-samples-leaf 16
          'min-samples-split 17
          'min-impurity-decrease 0.5
          'bootstrap #f
          'max-samples 0.25
          'random-state 18
          'n-streams 19
          'max-batch-size 20))

(test-case "each option is the argument of its name"
  (define wanted (hash-set* distinct 'max-features-mode 0 'max-features 3.0 'bootstrap 0))
  (check-equal? (forest-arguments/who 'fit distinct rows columns)
                (for/list ([name (in-list (rest argument-names))])
                  (hash-ref wanted name))))
