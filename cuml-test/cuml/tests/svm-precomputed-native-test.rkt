#lang racket/base

(require (only-in cuml/svm svc-decision-function svc-fit svr-fit svr-predict)
         (only-in rackunit test-case)
         (only-in raft device-vector->list)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" on-vector worst)
         (only-in "private/linear-data.rkt" check-law-case dtypes on-matrix)
         (only-in "private/svm-data.rkt"
                  dyadic-blobs
                  dyadic-regression
                  fresh-rows
                  gram-rows
                  gram-source))

(define native-bounds '((poly 1/4 2 1 0.022) (rbf 1/8 3 0 0.0022)))

(define families
  `((svc ,dyadic-blobs
         ,(lambda (X y _dt kws kvs) (keyword-apply svc-fit kws kvs (list X y)))
         ,svc-decision-function)
    (svr ,dyadic-regression
         ,(lambda (X y dt kws kvs)
            (keyword-apply svr-fit kws kvs (list X (on-vector (map exact->inexact y) dt))))
         ,svr-predict)))

(define trials '((300 4 1) (300 4 2) (2000 10 1)))

(test-gpu "N: a host-rounded poly or rbf matrix decides within tolerance of the native kernel"
  (for* ([family (in-list families)]
         [shape (in-list trials)]
         [dt (in-list dtypes)]
         [kind (in-list native-bounds)])
    (define-values (name data fit-of decide) (apply values family))
    (define-values (n d seed) (apply values shape))
    (define-values (kernel γ degree coef0 bound) (apply values kind))
    (test-case (format "~a ~a ~ax~a seed ~a ~a" name dt n d seed kernel)
      (define-values (X y) (data n d seed))
      (define fresh (fresh-rows 200 d n))
      (define source (gram-source X kernel γ degree coef0))
      (define native
        (fit-of (on-matrix X dt)
                y
                dt
                '(#:coef0 #:degree #:gamma #:kernel)
                (list (exact->inexact coef0) degree (exact->inexact γ) kernel)))
      (define ours (fit-of (on-matrix (gram-rows source X) dt) y dt '(#:kernel) '(precomputed)))
      (check-law-case "N"
                      (worst (device-vector->list (decide ours
                                                          (on-matrix (gram-rows source fresh) dt)))
                             (device-vector->list (decide native (on-matrix fresh dt))))
                      bound))))
