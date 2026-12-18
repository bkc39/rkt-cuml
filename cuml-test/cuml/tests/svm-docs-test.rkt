#lang racket/base

(require (only-in cuml fit score svc svr)
         (only-in cuml/svm
                  svc-decision-function
                  svc-fit
                  svc-multiclass-result-class-weight
                  svc-multiclass-result-estimators
                  svc-predict
                  svc-result-n-support
                  svc-result-support
                  svc-result-support-vectors
                  svr-fit
                  svr-predict
                  svr-result-n-support)
         (only-in rackunit check-equal?)
         (only-in raft device-vector->list list*->device-matrix list->device-vector shape)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/cuml-error.rkt" check-cuml-error))

(define (X)
  (list*->device-matrix '((0.0 0.0) (0.0 1.0) (1.0 0.0) (3.0 3.0) (3.0 4.0) (4.0 3.0))
                        #:dtype 'float64))

(define y '(a a a b b b))

(test-gpu "the manual: svc-fit's support, decisions and labels"
  (define r (svc-fit (X) y #:kernel 'linear))
  (check-equal? (svc-result-n-support r) '(2 1))
  (check-equal? (device-vector->list (svc-result-support r)) '(1 2 3))
  (check-equal? (device-vector->list (svc-decision-function r (X)))
                (list -1.4000236012070328
                      -1.0000590030175827
                      -0.9999704984912083
                      1.0000295015087912
                      1.3999940996982414
                      1.4000826042246157))
  (check-equal? (svc-predict r (X)) y))

(test-gpu "the manual: svc-fit's refusals"
  (check-cuml-error 'logic
                    "svc-fit: y: expected at least two classes, got one ('a)"
                    (lambda () (svc-fit (X) '(a a a a a a))))
  (check-cuml-error 'logic
                    "svc-fit: gamma: expected 'scale, 'auto or a finite real at least 0, got -1.0"
                    (lambda () (svc-fit (X) y #:gamma -1.0))))

(define (gram as bs)
  (list*->device-matrix (for/list ([a (in-list as)])
                          (for/list ([b (in-list bs)])
                            (for/sum ([x (in-list a)] [z (in-list b)]) (* x z))))
                        #:dtype 'float64))

(define rows '((0.0 0.0) (0.0 1.0) (1.0 0.0) (3.0 3.0) (3.0 4.0) (4.0 3.0)))

(test-gpu "the manual: svc-fit on a precomputed kernel matrix"
  (define p (svc-fit (gram rows rows) y #:kernel 'precomputed))
  (check-equal? (device-vector->list (svc-result-support p)) '(1 2 3))
  (check-equal? (svc-result-support-vectors p) #f)
  (check-equal? (svc-predict p (gram '((0.5 0.5) (3.5 3.5)) rows)) '(a b))
  (check-cuml-error 'logic
                    "svc-fit: X: expected a square kernel matrix, got 6x2"
                    (lambda () (svc-fit (gram rows '((0.0 0.0) (1.0 1.0))) y #:kernel 'precomputed))))

(define (X3)
  (list*->device-matrix
   '((0.0 0.0) (0.0 1.0) (1.0 0.0) (1.0 1.0) (4.0 0.0) (5.0 0.0) (0.0 4.0) (1.0 4.0) (0.0 5.0))
   #:dtype 'float64))

(define y3 '(a a a a b b c c c))

(test-gpu "the manual: svc-fit with three classes"
  (define m (svc-fit (X3) y3 #:kernel 'linear))
  (check-equal? (length (svc-multiclass-result-estimators m)) 3)
  (check-equal? (svc-predict m (X3)) y3)
  (check-equal? (shape (svc-decision-function m (X3))) '(9 3))
  (check-equal? (svc-multiclass-result-class-weight
                 (svc-fit (X3) y3 #:kernel 'linear #:class-weight 'balanced))
                '(0.75 1.5 1.0))
  (check-cuml-error
   'logic
   "svc-fit: class-weight: expected #f, 'balanced or a hash from labels to positive finite reals, got '#hash((a . 0))"
   (lambda () (svc-fit (X3) y3 #:class-weight (hash 'a 0)))))

(test-gpu "the manual: the estimator scores its training rows"
  (check-equal? (score (fit (svc #:kernel 'linear) (X) y) (X) y) 1.0))

(define (Xr)
  (list*->device-matrix '((1.0) (2.0) (3.0) (4.0) (5.0)) #:dtype 'float32))

(define (yr)
  (list->device-vector '(1.1 4.0 5.0 3.9 1.0) #:dtype 'float32))

(test-gpu "the manual: svr-fit's support and predictions"
  (define s (svr-fit (Xr) (yr) #:C 10.0))
  (check-equal? (svr-result-n-support s) 5)
  (check-equal?
   (device-vector->list (svr-predict s (Xr)))
   '(1.2000865936279297 3.900089740753174 5.100295066833496 3.7994391918182373 1.1000901460647583)))

(test-gpu "the manual: svr-fit's refusals"
  (check-cuml-error 'logic
                    "svr-fit: epsilon: expected a nonnegative finite real, got -0.1"
                    (lambda () (svr-fit (Xr) (yr) #:epsilon -0.1)))
  (check-cuml-error
   'logic
   "svr-fit: y: the targets of positive weight span less than 2·epsilon + tol, so the fit has no support vectors; lower #:epsilon or #:tol"
   (lambda () (svr-fit (Xr) (list->device-vector '(2.0 2.0 2.0 2.0 2.0) #:dtype 'float32)))))

(test-gpu "the manual: the svr estimator scores its training rows"
  (check-equal? (score (fit (svr #:C 10.0) (Xr) (yr)) (Xr) (yr)) 0.9962601330742042))
