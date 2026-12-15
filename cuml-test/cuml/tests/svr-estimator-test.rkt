#lang racket/base

(require (only-in cuml r2-score svr svr-model svr?)
         (only-in cuml/estimator estimator-params estimator-set-params fit fitted? predict score)
         (only-in cuml/svm svr-fit svr-predict)
         (only-in racket/list make-list)
         (only-in rackunit check-equal? check-false check-true test-case)
         (only-in raft device-vector->list)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" on-vector)
         (only-in "private/linear-data.rkt" dtypes on-matrix)
         (only-in "private/svr-data.rkt" dyadic-regression svr-result->svm-fit))

(test-case "parameters round-trip and print"
  (define e (svr #:C 2.5 #:kernel 'poly #:degree 2 #:gamma 'auto #:epsilon 0.25))
  (check-true (svr? e))
  (check-false (fitted? e))
  (check-false (svr-model e))
  (check-equal? (hash-ref (estimator-params e) 'C) 2.5)
  (check-equal? (hash-ref (estimator-params e) 'epsilon) 0.25)
  (check-equal? (hash-ref (estimator-params e) 'kernel) 'poly)
  (check-equal? (estimator-params (estimator-set-params e (estimator-params e))) (estimator-params e))
  (check-equal? (hash-ref (estimator-params (estimator-set-params e (hash 'epsilon 0.5))) 'epsilon)
                0.5)
  (check-equal? (format "~v" (svr #:epsilon 0.25)) "#<svr #:epsilon 0.25>"))

(define-values (rows targets) (dyadic-regression 120 3 6))

(test-gpu "fit, predict and score equal the procedures"
  (for ([dt (in-list dtypes)])
    (test-case (format "~a" dt)
      (define X (on-matrix rows dt))
      (define y (on-vector targets dt))
      (define w
        (on-vector (for/list ([i (in-range 120)])
                     (if (odd? i) 2.0 1.0))
                   dt))
      (define e (fit (svr #:C 2.0 #:epsilon 0.05) X y #:sample-weight w))
      (define r (svr-fit X y #:C 2.0 #:epsilon 0.05 #:sample-weight w))
      (check-true (fitted? e))
      (check-equal? (svr-result->svm-fit (svr-model e)) (svr-result->svm-fit r))
      (check-equal? (device-vector->list (predict e X)) (device-vector->list (svr-predict r X)))
      (check-equal? (score e X y) (r2-score y (svr-predict r X)))
      (check-equal? (score e X y #:sample-weight w) (r2-score y (svr-predict r X) #:sample-weight w))
      (check-equal? (svr-result->svm-fit
                     (svr-model (fit (svr) X y #:sample-weight (on-vector (make-list 120 1.0) dt))))
                    (svr-result->svm-fit (svr-model (fit (svr) X y)))))))
