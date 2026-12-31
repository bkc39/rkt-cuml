#lang racket/base

(require (only-in cuml/ensemble random-forest-regressor-predict)
         (only-in cuml/metrics r2-score)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft device-vector->list)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in threading ~>)
         (only-in "private/common-data.rkt" on-vector unit-roundoff)
         (only-in "private/linear-data.rkt" dtypes on-matrix)
         (only-in "private/random-forest-data.rkt" fitted-parts result->host-forest)
         (only-in "private/random-forest-regression-data.rkt"
                  fit-regression
                  grid-regression
                  real-regression
                  regression))

(define rows 200)

(define (moved p by)
  (match-define (regression features targets) p)
  (regression features (map (lambda (y) (+ y by)) targets)))

(define (lower-median ys)
  (list-ref (sort ys <) (sub1 (quotient (add1 (length ys)) 2))))

(define (far dt)
  (if (eq? dt 'float32)
      (expt 2.0 12)
      (expt 2.0 30)))

(define (predictions r features dt)
  (~> r (random-forest-regressor-predict (on-matrix features dt)) device-vector->list))

(define (structure r)
  (define-values (_ importances) (fitted-parts r))
  (list (result->host-forest r #:without '(leaf-value)) importances))

(test-gpu "targets far from 0 grow the trees of the targets less their median"
  (for* ([dt (in-list dtypes)]
         [side (in-list '(1 -1))]
         [options (in-list (list (hasheq) (hasheq 'bootstrap #f 'max-depth 4)))])
    (test-case (format "~a, ~a, ~e" dt side options)
      (define p (grid-regression rows 5))
      (match-define (regression features targets) p)
      (define median (lower-median targets))
      (define by (* side (far dt)))
      (define (grow q)
        (fit-regression q dt (hash-set options 'n-estimators 5)))
      (define distant (grow (moved p by)))
      (define near (grow (moved p (- median))))
      (check-equal? (structure distant) (structure near))
      (define centre (+ by median))
      (define within (* 8 (unit-roundoff dt) (abs centre)))
      (for ([got (in-list (predictions distant features dt))]
            [deviation (in-list (predictions near features dt))])
        (check-true (<= (abs (- got centre deviation)) within)
                    (format "~e, not ~e" got (+ centre deviation)))))))

(define (training-score p dt)
  (match-define (regression features targets) p)
  (define r (fit-regression p dt (hasheq 'n-estimators 20)))
  (r2-score (on-vector targets) (on-vector (predictions r features dt))))

(test-gpu "in float32 real targets far from 0 are learnt as well as in float64"
  (for ([by (in-list '(0 1000 30000 -30000))])
    (test-case (format "about ~a" by)
      (define p (moved (real-regression 1000 1) by))
      (define double (training-score p 'float64))
      (check-true (> double 0.8) (format "~a" double))
      (check-true (< (abs (- double (training-score p 'float32))) 0.02)
                  (format "~a, not ~a" (training-score p 'float32) double)))))
