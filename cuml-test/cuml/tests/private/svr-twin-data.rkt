#lang racket/base

(require (for-syntax racket/base)
         (only-in cuml/svm svr-fit svr-predict svr-result-support)
         (only-in racket/match match-define struct*)
         (only-in racket/math sqr)
         (only-in racket/runtime-path define-runtime-path)
         (only-in rackunit check-true test-case)
         (only-in raft device-vector->list)
         (only-in "common-data.rkt" on-vector worst)
         (only-in "linear-data.rkt" check-law-case law-case on-matrix)
         (only-in "python-env.rkt" floats->bits)
         (only-in "real-mbsgd-data.rkt" diabetes)
         (only-in "svm-data.rkt" dyadic-regression)
         (only-in "svm-twin-data.rkt"
                  check-cuml-twins
                  differs-only-on?
                  fitted-trials
                  fixture
                  resolved
                  trial
                  twin
                  twin-gammas
                  twin-sklearn-bounds))

(provide check-svr-sklearn-twins
         check-svr-twins
         diabetes-fixture
         svr-twin
         svr-twin-fixtures
         twin-epsilon)

(define-runtime-path svr-script "../python/svr_twin.py")

(define twin-epsilon 0.1)

(define svr-twin
  (twin svr-script
        (lambda (X ys dt kernel gamma)
          (svr-fit X (on-vector ys dt) #:kernel kernel #:gamma gamma #:epsilon twin-epsilon))
        (lambda (ys dt) (floats->bits dt (device-vector->list (on-vector ys dt))))
        (hasheq 'epsilon twin-epsilon)
        (lambda (r X dt)
          (hasheq 'predict_bits (floats->bits dt (device-vector->list (svr-predict r X)))))
        (hasheq 'linear 0.011 'poly 0.022 'rbf 0.0025)))

(define (regression n d seed)
  (define-values (rows targets) (dyadic-regression n d seed))
  (fixture (format "regression ~ax~a" n d) rows targets))

(define (standardised ys)
  (define n (length ys))
  (define mean (/ (apply + ys) n))
  (define sd (sqrt (/ (for/sum ([y (in-list ys)]) (sqr (- y mean))) n)))
  (for/list ([y (in-list ys)])
    (/ (- y mean) sd)))

(define (diabetes-fixture)
  (define-values (rows targets) (diabetes #:standardise? #t))
  (fixture "diabetes" rows (standardised targets)))

(define (svr-twin-fixtures)
  (list (regression 300 4 5) (regression 2000 10 6)))

(define tube-tol 5e-3)

(define (on-tube? y p)
  (<= (abs (- (abs (- y p)) twin-epsilon)) tube-tol))

(define (check-svr-sklearn-twins trials)
  (define-values (fits answers) (fitted-trials svr-twin "sklearn-fit" trials resolved))
  (for ([t (in-list trials)]
        [r (in-list fits)]
        [theirs (in-list answers)])
    (match-define (struct* trial
                           ([fixture (struct* fixture ([name name] [rows rows] [labels ys]))]
                            [dtype dt]
                            [kernel kernel]))
      t)
    (test-case (format "~a ~a ~a" name dt kernel)
      (define ours (device-vector->list (svr-predict r (on-matrix rows dt))))
      (define their-predictions (hash-ref theirs 'predict))
      (define y (device-vector->list (on-vector ys dt)))
      (check-law-case "S1"
                      (worst ours their-predictions)
                      (hash-ref (twin-sklearn-bounds svr-twin) kernel))
      (law-case "S2"
        (check-true (differs-only-on? (lambda (target p q)
                                        (and (on-tube? target p) (on-tube? target q)))
                                      (device-vector->list (svr-result-support r))
                                      (hash-ref theirs 'support)
                                      y
                                      ours
                                      their-predictions))))))

(define (check-svr-twins dt kernels)
  (check-cuml-twins svr-twin
                    (for*/list ([fx (in-list (svr-twin-fixtures))]
                                [kernel (in-list kernels)]
                                [gamma (in-list twin-gammas)])
                      (trial fx dt kernel gamma))))
