#lang racket/base

(require (only-in cuml/svm
                  svc-decision-function
                  svc-fit
                  svc-multiclass-result-classes
                  svc-multiclass-result-estimators
                  svc-predict
                  svc-result-classes
                  svc-result-support
                  svc-result?)
         (only-in racket/function curry)
         (only-in racket/list remove-duplicates)
         (only-in racket/match match match-define)
         (only-in rackunit check-equal? check-pred check-true test-case)
         (only-in raft
                  device-matrix
                  device-matrix->list*
                  device-vector->list
                  device-vector?
                  dtype
                  shape)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" on-vector)
         (only-in "private/linear-data.rkt" dtypes law-case on-matrix)
         (only-in "private/svm-data.rkt"
                  dyadic-blobs
                  dyadic-multiclass-blobs
                  kernels
                  result->svm-fit
                  shapes)
         (only-in "private/svm-multiclass.rkt" law-blobs problems-referee))

(define-values (rows labels) (dyadic-multiclass-blobs 160 3 4 43))

(test-gpu "a two-class fit is the binary fit, whatever the shape"
  (define-values (binary-rows binary-labels) (dyadic-blobs 120 3 7))
  (for* ([dt (in-list dtypes)]
         [kernel (in-list kernels)]
         [shape (in-list shapes)])
    (test-case (format "~a ~a ~a" dt kernel shape)
      (define X (on-matrix binary-rows dt))
      (define plain (svc-fit X binary-labels #:kernel kernel))
      (define shaped (svc-fit X binary-labels #:kernel kernel #:decision-function-shape shape))
      (check-pred svc-result? shaped)
      (check-equal? (result->svm-fit shaped) (result->svm-fit plain))
      (check-equal? (device-vector->list (svc-decision-function shaped X))
                    (device-vector->list (svc-decision-function plain X))))))

(define (support-labels e)
  (remove-duplicates (for/list ([i (in-list (device-vector->list (svc-result-support e)))])
                       (list-ref labels i))))

(test-gpu "there is one binary fit per pair or per class, in scikit-learn's order"
  (for* ([dt (in-list dtypes)]
         [shape (in-list shapes)])
    (define m (svc-fit (on-matrix rows dt) labels #:kernel 'linear #:decision-function-shape shape))
    (define estimators (svc-multiclass-result-estimators m))
    (test-case (format "~a ~a" dt shape)
      (check-equal? (length estimators) (if (eq? shape 'ovo) 6 4))
      (for ([e (in-list estimators)]
            [problem (in-list (problems-referee 4 shape))])
        (match problem
          [(cons -1 c) (check-true (and (member c (support-labels e)) #t))]
          [(cons i j) (check-equal? (sort (support-labels e) <) (list i j))])))))

(test-gpu "each binary fit's classes are 0 and 1"
  (for ([shape (in-list shapes)])
    (define m (svc-fit (on-matrix rows 'float32) labels #:decision-function-shape shape))
    (for ([e (in-list (svc-multiclass-result-estimators m))])
      (check-equal? (svc-result-classes e) '(0 1)))))

(test-gpu "the decision is n by k, float64 one-vs-one and the fit's dtype one-vs-rest"
  (for* ([dt (in-list dtypes)]
         [form (in-list shapes)])
    (define X (on-matrix rows dt))
    (define D (svc-decision-function (svc-fit X labels #:decision-function-shape form) X))
    (test-case (format "~a ~a" dt form)
      (check-equal? (shape D) (list (length rows) 4))
      (check-equal? (dtype D) (if (eq? form 'ovo) 'float64 dt)))))

(test-gpu "a zero-row X has a zero-row decision of k columns and no predictions"
  (for* ([dt (in-list dtypes)]
         [form (in-list shapes)])
    (define m (svc-fit (on-matrix rows dt) labels #:decision-function-shape form))
    (define empty (device-matrix 0 3 #:dtype dt))
    (define D (svc-decision-function m empty))
    (test-case (format "~a ~a" dt form)
      (check-equal? (shape D) '(0 4))
      (check-equal? (dtype D) (if (eq? form 'ovo) 'float64 dt))
      (check-equal? (svc-predict m empty) '())))
  (define coded (svc-fit (on-matrix rows 'float64) (on-vector labels 'int32) #:kernel 'linear))
  (define none (svc-predict coded (device-matrix 0 3 #:dtype 'float64)))
  (check-pred device-vector? none)
  (check-equal? (shape none) '(0))
  (check-equal? (dtype none) 'int32))

(define encodings
  `((reals (10 20 30 40) #f) (strings ("a" "b" "c" "d") #f)
                             (symbols (w x y z) #f)
                             (int32 (0 1 2 3) int32)
                             (int64 (3 5 7 9) int64)
                             (float64 (-1.0 0.0 2.0 8.0) float64)))

(test-gpu "labels come back in y's kind, each the class of the codes fit's prediction"
  (define X (on-matrix rows 'float64))
  (define codes-prediction (svc-predict (svc-fit X labels #:kernel 'linear) X))
  (for ([enc (in-list encodings)])
    (match-define (list name classes device) enc)
    (define named (map (curry list-ref classes) labels))
    (define y
      (if device
          (on-vector named device)
          named))
    (test-case (format "~a" name)
      (define m (svc-fit X y #:kernel 'linear))
      (define got (svc-predict m X))
      (check-equal? (svc-multiclass-result-classes m)
                    (if (eq? device 'float64)
                        (map exact->inexact classes)
                        classes))
      (define expected (map (curry list-ref (svc-multiclass-result-classes m)) codes-prediction))
      (cond
        [device
         (check-pred device-vector? got)
         (check-equal? (dtype got) device)
         (check-equal? (device-vector->list got) expected)]
        [else (check-equal? got expected)]))))

(test-gpu "a multiclass fit and its predictions repeat bitwise"
  (for* ([dt (in-list dtypes)]
         [shape (in-list shapes)])
    (define-values (law-rows law-labels) (law-blobs 3))
    (define X (on-matrix law-rows dt))
    (define (fitted)
      (define m (svc-fit X law-labels #:decision-function-shape shape))
      (list (map result->svm-fit (svc-multiclass-result-estimators m))
            (device-matrix->list* (svc-decision-function m X))
            (svc-predict m X)))
    (law-case "a multiclass fit and its predictions repeat bitwise"
      (check-equal? (fitted) (fitted)))))
