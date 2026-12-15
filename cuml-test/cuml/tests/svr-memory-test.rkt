#lang racket/base

(require (only-in cuml/svm svr-fit svr-predict)
         (only-in racket/list make-list)
         (only-in "private/common-data.rkt" on-vector)
         (only-in "private/linear-data.rkt" on-matrix)
         (only-in "private/process-memory.rkt" test-fit-memory)
         (only-in "private/svr-data.rkt" dyadic-regression))

(define (setup)
  (define-values (rows targets) (dyadic-regression 2000 6 41))
  (define X (on-matrix rows 'float32))
  (define y (on-vector targets 'float32))
  (define w
    (on-vector (for/list ([i (in-range 2000)])
                 (if (even? i) 1.0 2.0))
               'float32))
  (define-values (small-rows small-targets) (dyadic-regression 40 3 17))
  (define small (on-matrix small-rows 'float32))
  (define small-y (on-vector small-targets 'float32))
  (define one-weight (on-vector (cons -1.0 (make-list 39 1.0)) 'float32))
  (values (lambda ()
            (define r (svr-fit X y #:kernel 'rbf #:sample-weight w))
            (svr-predict r X))
          (list (list "svr-fit: sample-weight: negative weight -1 at row 0"
                      (lambda () (svr-fit small small-y #:sample-weight one-weight)))
                (list #rx"^svr-fit: the kernel can overflow "
                      (lambda () (svr-fit small small-y #:gamma 1e30)))
                (list #rx"^svr-fit: y: the targets of positive weight span at most "
                      (lambda () (svr-fit small small-y #:epsilon 100.0))))))

(define fit-and-predict-buffers 5)

(test-fit-memory "svr"
                 #:rounds 100
                 #:sample-every 10
                 #:setup setup
                 #:buffers-per-round fit-and-predict-buffers
                 #:buffers-per-refusal 0)
