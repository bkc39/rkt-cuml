#lang racket/base

(require (only-in cuml/ensemble random-forest-classifier-params)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-false check-true test-case)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/python-env.rkt" test-twin)
         (only-in "private/random-forest-data.rkt" grid-problem problem problem-features)
         (only-in "private/random-forest-twin-data.rkt"
                  bytes-in
                  fitted
                  forest-bytes
                  forest-params
                  problem->fixture
                  python-answers
                  trial))

(test-twin "the hyperparameters are Python cuML's, with seed 0 for its None"
  (define theirs (forest-params '(max-leaves oob-score)))
  (check-false (hash-ref theirs 'random-state))
  (check-equal? (hash-set theirs 'random-state 0) (random-forest-classifier-params)))

(define columns 22)

(define wide
  (let ()
    (define p (grid-problem 120 3 2))
    (define features
      (for/list ([row (in-list (problem-features p))]
                 [i (in-naturals 1)])
        (append row
                (for/list ([j (in-range 3 (sub1 columns))])
                  (/ (modulo (* i j) 29) 8.0)))))
    (problem->fixture 'wide (struct-copy problem p [features features]) features)))

(define (grown dt m)
  (forest-bytes (fitted dt (trial wide (hasheq 'n-estimators 3 'max-features m) #f))))

(test-twin "Python's 13 of 22 columns are 12, and ours are 13"
  (for ([dt (in-list dtypes)])
    (test-case (format "~a" dt)
      (match-define (list theirs)
        (python-answers dt
                        (list (trial wide (hasheq) #f))
                        #:settings (lambda (_) (hasheq 'n_estimators 3 'max_features 13))))
      (check-true (equal? (bytes-in theirs) (grown dt 12)))
      (check-false (equal? (bytes-in theirs) (grown dt 13))))))
