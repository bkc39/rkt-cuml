#lang racket/base

(require (only-in cuml/svm svc-decision-function svc-fit svc-predict)
         (only-in "private/common-data.rkt" with-element)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/process-memory.rkt" test-fit-memory)
         (only-in "private/svm-data.rkt" dyadic-multiclass-blobs shapes)
         (only-in "private/svm-precomputed.rkt" linear-gram))

(define (setup)
  (define-values (rows labels) (dyadic-multiclass-blobs 400 5 4 47))
  (define X (on-matrix rows 'float32))
  (define G (on-matrix (linear-gram rows) 'float32))
  (define-values (small-rows small-labels) (dyadic-multiclass-blobs 60 3 3 53))
  (define first-two
    (for/first ([l (in-list small-labels)]
                [i (in-naturals)]
                #:when (= l 2))
      i))
  (define nan-row (on-matrix (with-element small-rows first-two '(+nan.0 0.0 0.0)) 'float32))
  (define flat
    (on-matrix (for/list ([r (in-list small-rows)]
                          [l (in-list small-labels)])
                 (if (< l 2)
                     '(1.5 1.5 1.5)
                     r))
               'float32))
  (define small (on-matrix small-rows 'float32))
  (values
   (lambda ()
     (for ([shape (in-list shapes)])
       (define m (svc-fit X labels #:decision-function-shape shape))
       (svc-decision-function m X)
       (svc-predict m X))
     (define balanced (svc-fit X labels #:class-weight 'balanced))
     (svc-decision-function balanced X)
     (svc-predict balanced X)
     (define p (svc-fit G labels #:kernel 'precomputed))
     (svc-decision-function p G)
     (svc-predict p G))
   (list
    (list
     (format
      "svc-fit: X: row ~a, column 0: expected a finite value, got nan; fitting class 0 against class 2"
      first-two)
     (lambda () (svc-fit nan-row small-labels)))
    (list
     "svc-fit: gamma 'scale: X has zero variance; pass a numeric #:gamma; fitting class 0 against class 1"
     (lambda () (svc-fit flat small-labels)))
    (list "svc-fit: class-weight: classes (1 2) are not in class-weight"
          (lambda () (svc-fit small small-labels #:class-weight (hash 0 2.0 7 1.0)))))))

(define ovo-buffers (+ 1 (* 6 4) 6 1 6))

(define ovr-buffers (+ 1 (* 4 4) 4 1 4))

(define precomputed-buffers (+ 1 (* 6 3) 6 1 6))

(define balanced-buffers (+ ovo-buffers 1))

(define encoded-codes 1)

(define first-pair-deposit 4)

(test-fit-memory "multiclass svc"
                 #:rounds 20
                 #:sample-every 5
                 #:setup setup
                 #:buffers-per-round (+ ovo-buffers ovr-buffers precomputed-buffers balanced-buffers)
                 #:buffers-per-refusal
                 (list (+ encoded-codes first-pair-deposit) encoded-codes encoded-codes))
