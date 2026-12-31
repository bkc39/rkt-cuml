#lang racket/base

(require (only-in cuml
                  fit
                  random-forest-classifier
                  random-forest-classifier-fit
                  random-forest-classifier-model
                  random-forest-regressor
                  random-forest-regressor-fit
                  random-forest-regressor-model)
         (only-in racket/list first)
         (only-in racket/match match-define)
         (only-in racket/math nan?)
         (only-in rackunit check-equal? check-false check-true test-case)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" on-vector)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/random-forest-data.rkt"
                  dyadic-weights
                  fit-problem
                  grid-problem
                  grown-of
                  problem
                  problem-codes
                  problem-features)
         (only-in "private/random-forest-oob-laws.rkt" bags oob-of)
         (only-in "private/random-forest-regression-data.rkt"
                  fit-regression
                  grid-regression
                  regression
                  regression-targets))

(define rows 60)

(define fits
  (list (list "classifier" fit-problem (grid-problem rows 3 7))
        (list "regressor" fit-regression (grid-regression rows 7))))

(define (over-fits check)
  (for* ([fit (in-list fits)]
         [dt (in-list '(float32 float64))])
    (match-define (list name fit-of p) fit)
    (test-case (format "~a, ~a" name dt)
      (check (lambda (options #:weights [weights #f]) (fit-of p dt options #:weights weights))))))

(test-gpu "out-of-bag scores leave the forest and its importances as they are"
  (over-fits (lambda (fit)
               (define options (hasheq 'n-estimators 10 'max-samples 0.5))
               (define plain (fit options))
               (define scored (fit (hash-set options 'oob-score #t)))
               (check-equal? (grown-of scored) (grown-of plain))
               (define-values (score means) (oob-of plain))
               (check-false score)
               (check-false means)
               (define-values (own-score own-means) (oob-of scored))
               (check-true (flonum? own-score))
               (check-equal? (length own-means) rows))))

(test-gpu "a row of weight 0 has an answer from every tree"
  (define weights (dyadic-weights rows 5 #:zeros? #t))
  (check-true (ormap zero? weights))
  (over-fits (lambda (fit)
               (define-values (_score means)
                 (oob-of (fit (hasheq 'n-estimators 1 'oob-score #t) #:weights weights)))
               (for ([row (in-list means)]
                     [w (in-list weights)]
                     #:when (zero? w))
                 (check-false (nan? (first row)))))))

(define (oob-parts r)
  (define-values (score means) (oob-of r))
  (list score means))

(test-gpu "an estimator's model holds the out-of-bag results of its fit"
  (define X (on-matrix (problem-features (grid-problem rows 2 7)) 'float32))
  (define codes (on-vector (problem-codes (grid-problem rows 2 7)) 'int32))
  (define targets (on-vector (regression-targets (grid-regression rows 7)) 'float32))
  (check-equal? (oob-parts (random-forest-classifier-model
                            (fit (random-forest-classifier #:oob-score #t) X codes)))
                (oob-parts (random-forest-classifier-fit X codes #:oob-score #t)))
  (check-equal? (oob-parts (random-forest-regressor-model
                            (fit (random-forest-regressor #:oob-score #t) X targets)))
                (oob-parts (random-forest-regressor-fit X targets #:oob-score #t))))

(define refused "oob-score: every tree drew every row; raise #:n-estimators or lower #:max-samples")

(test-gpu "a fit whose trees drew every row is refused, and no other"
  (define features '((0.0) (1.0)))
  (define both
    (for/list ([seed (in-range 12)])
      (define options (hasheq 'n-estimators 1 'random-state seed 'oob-score #t))
      (define drew-both? (equal? (bags 2 options) '((#t #t))))
      (for ([name (in-list '(classifier regressor))]
            [fit (in-list
                  (list (lambda () (fit-problem (problem features '(0 1) 2) 'float32 options))
                        (lambda ()
                          (fit-regression (regression features '(0.0 1.0)) 'float32 options))))])
        (cond
          [drew-both? (check-cuml-error 'logic (format "random-forest-~a-fit: ~a" name refused) fit)]
          [else
           (define-values (score _means) (oob-of (fit)))
           (check-equal? score 0.0)]))
      drew-both?))
  (check-true (and (memq #t both) (memq #f both) #t)))
