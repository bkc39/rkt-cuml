#lang racket/base

(require (only-in cuml/core/private/deposit deposit-for/who)
         (only-in racket/list index-of list-set)
         (only-in racket/match match-define)
         (only-in rackunit test-case)
         (only-in raft current-device-resources)
         (only-in "cuml-error.rkt" check-cuml-error))

(provide argument-names
         argument-refusals
         changed-arguments
         check-argument-refusals
         run-fit-job)

;; What every fit job takes from its criterion on, in the order of the C
;; signature.
(define argument-names
  '(split-criterion n-estimators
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

(define argument-refusals
  '(["oob-score: given without bootstrap" (oob-score . 1) (bootstrap . 0)]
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

(define (changed-arguments names sound changes)
  (for/fold ([arguments sound]) ([change (in-list changes)])
    (match-define (cons name v) change)
    (list-set arguments (index-of names name) v)))

;; data and arguments are what job takes before and after its three deposits.
(define (run-fit-job job data arguments)
  (define resources (current-device-resources))
  (define deposits
    (for/list ([_ (in-range 3)])
      (deposit-for/who 'fit resources)))
  (apply job 'fit resources (append data deposits arguments)))

(define (check-argument-refusals refusals run)
  (for ([refusal (in-list refusals)])
    (match-define (cons message changes) refusal)
    (test-case message
      (check-cuml-error 'logic (string-append "fit: " message) (lambda () (run changes))))))
