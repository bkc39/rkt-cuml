#lang racket/base

(require (only-in cuml/ensemble random-forest-classifier-params)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-false check-true test-case)
         (only-in "private/linear-data.rkt" dtypes)
         (only-in "private/python-env.rkt" test-twin)
         (only-in "private/random-forest-data.rkt" problem-features wide-columns wide-problem)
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

(define wide (let ([p (wide-problem 120)]) (problem->fixture 'wide p (problem-features p))))

(define (three-trees m)
  (trial wide (hasheq 'n-estimators 3 'max-features m) #f))

(define (grown dt m)
  (forest-bytes (fitted dt (three-trees m))))

(test-twin "Python's 13 of 22 columns are 12, and ours are 13"
  (for ([dt (in-list dtypes)])
    (test-case (format "~a" dt)
      (match-define (list theirs)
        (python-answers dt
                        (list (three-trees 13))
                        #:settings (lambda (_) (hasheq 'n_estimators 3 'max_features 13))))
      (check-true (equal? (bytes-in theirs) (grown dt 12)))
      (check-false (equal? (bytes-in theirs) (grown dt 13))))))

(test-twin "a ratio half a column over asks Python for our columns, and 1 for all of them"
  (define counts (list 13 wide-columns))
  (for ([dt (in-list dtypes)])
    (for ([m (in-list counts)]
          [theirs (in-list (python-answers dt (map three-trees counts)))])
      (test-case (format "~a of ~a columns, ~a" m wide-columns dt)
        (check-true (equal? (bytes-in theirs) (grown dt m)))))))
