#lang racket/base

(require (only-in cuml svc svc-model svc?)
         (only-in cuml/estimator
                  decision-function
                  estimator-params
                  estimator-set-params
                  fit
                  fitted?
                  predict
                  score)
         (only-in cuml/svm
                  svc-decision-function
                  svc-fit
                  svc-multiclass-result-estimators
                  svc-predict)
         (only-in racket/list count make-list)
         (only-in rackunit check-equal? check-false check-true test-case)
         (only-in raft device-matrix->list* device-vector->list)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in threading ~>)
         (only-in "private/common-data.rkt" on-vector)
         (only-in "private/linear-data.rkt" dtypes on-matrix)
         (only-in "private/svm-data.rkt" alternating-weights dyadic-blobs result->svm-fit shapes)
         (only-in "private/svm-multiclass.rkt" law-blobs)
         (only-in "private/svm-precomputed.rkt" linear-gram))

(test-case "parameters round-trip and print"
  (define e (svc #:C 2.5 #:kernel 'poly #:degree 2 #:gamma 'auto))
  (check-true (svc? e))
  (check-false (fitted? e))
  (check-equal? (hash-ref (estimator-params e) 'C) 2.5)
  (check-equal? (hash-ref (estimator-params e) 'kernel) 'poly)
  (check-equal? (hash-ref (estimator-params e) 'gamma) 'auto)
  (check-equal? (estimator-params (estimator-set-params e (estimator-params e))) (estimator-params e))
  (check-equal? (hash-ref (estimator-params (estimator-set-params e (hash 'tol 1e-4))) 'tol) 1e-4)
  (check-equal? (format "~v" (svc #:C 2.5)) "#<svc #:C 2.5>"))

(define-values (rows labels) (dyadic-blobs 120 3 6))

(test-gpu "fit, predict, decision and score equal the procedures"
  (for ([dt (in-list dtypes)])
    (test-case (format "~a" dt)
      (define X (on-matrix rows dt))
      (define w (on-vector (alternating-weights 120) dt))
      (define e (fit (svc #:kernel 'rbf #:C 2.0) X labels #:sample-weight w))
      (define r (svc-fit X labels #:kernel 'rbf #:C 2.0 #:sample-weight w))
      (check-true (fitted? e))
      (check-equal? (result->svm-fit (svc-model e)) (result->svm-fit r))
      (check-equal? (predict e X) (svc-predict r X))
      (check-equal? (device-vector->list (decision-function e X))
                    (device-vector->list (svc-decision-function r X)))
      (check-equal? (score e X labels)
                    (~> (count equal? (svc-predict r X) labels) (/ 120) exact->inexact))
      (check-equal?
       (result->svm-fit
        (svc-model (fit (svc) X labels #:sample-weight (on-vector (make-list 120 1.0) dt))))
       (result->svm-fit (svc-model (fit (svc) X labels)))))))

(test-gpu "E: a precomputed estimator predicts and scores on kernel rows"
  (for ([dt (in-list dtypes)])
    (test-case (format "~a" dt)
      (define G (on-matrix (linear-gram rows) dt))
      (define e (fit (svc #:kernel 'precomputed) G labels))
      (define r (svc-fit G labels #:kernel 'precomputed))
      (check-equal? (predict e G) (svc-predict r G))
      (check-equal? (score e G labels)
                    (~> (count equal? (svc-predict r G) labels) (/ 120) exact->inexact)))))

(test-gpu "a three-class estimator with class weights equals the procedures"
  (define-values (three-rows three-labels) (law-blobs 3))
  (for* ([dt (in-list dtypes)]
         [form (in-list shapes)])
    (test-case (format "~a ~a" dt form)
      (define X (on-matrix three-rows dt))
      (define e
        (fit (svc #:kernel 'linear #:class-weight 'balanced #:decision-function-shape form)
             X
             three-labels))
      (define r
        (svc-fit X three-labels #:kernel 'linear #:class-weight 'balanced #:decision-function-shape form))
      (check-equal? (map result->svm-fit (svc-multiclass-result-estimators (svc-model e)))
                    (map result->svm-fit (svc-multiclass-result-estimators r)))
      (check-equal? (predict e X) (svc-predict r X))
      (check-equal? (device-matrix->list* (decision-function e X))
                    (device-matrix->list* (svc-decision-function r X)))
      (check-equal? (score e X three-labels)
                    (~> (count equal? (svc-predict r X) three-labels)
                        (/ (length three-labels))
                        exact->inexact)))))
