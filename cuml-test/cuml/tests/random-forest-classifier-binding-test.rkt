#lang racket/base

(require (only-in cuml/core/private/deposit deposit-for/who)
         (only-in cuml/ensemble random-forest-classifier-params)
         (only-in cuml/ensemble/private/native cuml-ensemble-random-forest-classifier-fit-job)
         (only-in cuml/ensemble/private/random-forest forest-arguments/who)
         (only-in racket/list drop index-of list-set)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? test-case)
         (only-in raft current-device-resources list*->device-matrix list->device-vector)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/random-forest-data.rkt" grid-problem problem-codes problem-features))

(define rows 40)
(define columns 4)

;; The fit job's arguments after its deposits, in the order of the C signature.
(define names
  '(n-classes balanced
              split-criterion
              n-estimators
              max-depth
              max-leaf-nodes
              max-features-mode
              max-features
              n-bins
              min-samples-leaf
              min-samples-split
              min-impurity-decrease
              bootstrap
              max-samples
              random-state
              n-streams
              max-batch-size))

(define defaults (forest-arguments/who 'fit (random-forest-classifier-params) rows columns))

(define sound (list* 3 0 0 defaults))

(define (run-fit arguments #:class-weight [class-weight #f])
  (define p (grid-problem rows 3 1))
  (define resources (current-device-resources))
  (apply cuml-ensemble-random-forest-classifier-fit-job
         'fit
         resources
         (list*->device-matrix (problem-features p) #:dtype 'float32)
         (list->device-vector (problem-codes p) #:dtype 'int32)
         #f
         (and class-weight (list->device-vector class-weight #:dtype 'float64))
         (deposit-for/who 'fit resources)
         (deposit-for/who 'fit resources)
         arguments))

(define (changed changes)
  (for/fold ([arguments sound]) ([change (in-list changes)])
    (match-define (cons name v) change)
    (list-set arguments (index-of names name) v)))

(define refusals
  '(["n-classes: expected at least 2, got 1" (n-classes . 1)]
    ["split-criterion: unknown code 71" (split-criterion . 71)]
    ["n-estimators: expected at least 1, got -72" (n-estimators . -72)]
    ["max-depth: expected at least 1, or -1 for no limit, got -73" (max-depth . -73)]
    ["max-leaf-nodes: expected at least 2, or -1 for no limit, got -74" (max-leaf-nodes . -74)]
    ["max-features: unknown mode 75" (max-features-mode . 75)]
    ["max-features: expected at most 1, got 7.5" (max-features . 7.5)]
    ["n-bins: expected at most 1024, got 1076" (n-bins . 1076)]
    ["min-samples-leaf: expected at least 1, got -77" (min-samples-leaf . -77)]
    ["min-samples-split: expected at least 2, got -78" (min-samples-split . -78)]
    ["min-impurity-decrease: expected a finite value of at least 0, got -7.75"
     (min-impurity-decrease . -7.75)]
    ["max-samples: expected at most 1, got 7.25" (max-samples . 7.25)]
    ["max-samples: given without bootstrap; expected 1.0" (max-samples . 0.5) (bootstrap . 0)]
    ["n-streams: expected at least 1, got -79" (n-streams . -79)]
    ["max-batch-size: expected at least 1, got -80" (max-batch-size . -80)]))

(test-gpu "each argument of the fit job is the shim's argument of its name"
  (for ([refusal (in-list refusals)])
    (match-define (cons message changes) refusal)
    (test-case message
      (check-cuml-error 'logic
                        (string-append "fit: " message)
                        (lambda () (run-fit (changed changes))))))
  (check-cuml-error 'logic
                    "fit: class-weight: expected none with balanced"
                    (lambda () (run-fit (changed '((balanced . 1))) #:class-weight '(1.0 2.0 4.0)))))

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
                (for/list ([name (in-list (drop names 3))])
                  (hash-ref wanted name))))
