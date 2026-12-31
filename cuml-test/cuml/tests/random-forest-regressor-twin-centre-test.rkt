#lang racket/base

(require (only-in cuml random-forest-regressor-model)
         (only-in cuml/estimator predict)
         (only-in cuml/metrics r2-score)
         (only-in racket/list shuffle)
         (only-in racket/match match-define struct*)
         (only-in racket/math exact-round)
         (only-in rackunit check-false check-true)
         (only-in raft device-vector->list)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in threading ~>)
         (only-in "private/common-data.rkt" on-vector seeded)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/python-env.rkt" test-twin)
         (only-in "private/random-forest-data.rkt" grid-problem grown-bytes grown-of problem-features)
         (only-in "private/random-forest-regression-data.rkt" regression)
         (only-in "private/random-forest-regression-twin-data.rkt"
                  check-python
                  fitted
                  python-answers
                  regression->fixture)
         (only-in "private/random-forest-twin-data.rkt" bytes-in check-python-twins fixture trial))

(define rows 200)
(define grid (problem-features (grid-problem rows 2 1)))

(define (sixty-fourths v)
  (/ (exact-round (* 64 v)) 64.0))

(define (trial-of name features targets #:trees trees)
  (trial (regression->fixture name (regression features targets) features)
         (hasheq 'n-estimators trees)
         #f))

;; Where every bit of a target counts, so that a centre moves the gains.
(define middle 101.296875)

;; Three targets in five evenly up to near from the middle, and the others far from
;; it. float32's are centred where their standard deviation is below 6.33, or half
;; of them are within 4.27.
(define (around-middle name near far)
  (define close (* 3/5 rows))
  (define steps
    (for/list ([i (in-range close)])
      (sixty-fourths (* near (- (/ (* 2 i) (sub1 close)) 1)))))
  (define ends
    (for/list ([i (in-range (- rows close))])
      (if (even? i)
          far
          (- far))))
  (trial-of name
            grid
            (seeded 1 (lambda () (shuffle (map (lambda (d) (+ middle d)) (append steps ends)))))
            #:trees 40))

(define (zero-row? i)
  (zero? (modulo i 10)))

;; 1000 and a signal of deviation 1, but for a tenth of 0s, which the last column
;; tells.
(define with-zeros
  (trial-of 'with-zeros
            (for/list ([row (in-list grid)]
                       [i (in-naturals)])
              (append row (list (if (zero-row? i) 1.0 0.0))))
            (for/list ([row (in-list grid)]
                       [i (in-naturals)])
              (match-define (list* a b _) row)
              (if (zero-row? i)
                  0.0
                  (sixty-fourths (+ 1000 (* 0.8 (- (+ a b) 3))))))
            #:trees 5))

(define (nonzero-rows xs)
  (for/list ([x (in-list xs)]
             [i (in-naturals)]
             #:unless (zero-row? i))
    x))

(define (score-of-others dt)
  (match-define (trial (struct* fixture ([features features] [labels targets])) _ _) with-zeros)
  (define predictions
    (~> with-zeros (fitted dt _) (predict (on-matrix features dt)) device-vector->list))
  (r2-score (on-vector (nonzero-rows targets) 'float64)
            (on-vector (nonzero-rows predictions) 'float64)))

(define uncentred (around-middle 'both-wide 5.4 9.5))
(define centred
  (list (around-middle 'half-close 4.8 10.0) (around-middle 'small-deviation 5.6 8.0) with-zeros))

(define (check-other-forest dt t theirs)
  (define ours (~> (fitted dt t) random-forest-regressor-model grown-of grown-bytes))
  (check-false (equal? ours (bytes-in theirs))))

(test-twin "in float32 'mse grows Python's forest, but not from targets that vary little, or half of them"
  (match-define (cons same others) (python-answers 'float32 (cons uncentred centred)))
  (check-python-twins 'float32 (list uncentred) (list same) #:check check-python)
  (check-python-twins 'float32 centred others #:check check-other-forest))

(test-twin "in float64 'mse grows Python's forest from the same targets"
  (check-python-twins 'float64 centred (python-answers 'float64 centred) #:check check-python))

(test-gpu "in float32 targets close together are learnt as in float64, whatever a tenth of 0s does"
  (define double (score-of-others 'float64))
  (check-true (> double 0.8) (format "~a" double))
  (define single (score-of-others 'float32))
  (check-true (< (abs (- double single)) 0.02) (format "~a, not ~a" single double)))
