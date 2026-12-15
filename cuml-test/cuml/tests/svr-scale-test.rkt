#lang racket/base

(require (only-in cuml/svm svr-fit svr-predict)
         (only-in racket/match match-define struct*)
         (only-in rackunit check-equal? test-case)
         (only-in raft device-vector->list)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" on-vector worst)
         (only-in "private/linear-data.rkt" check-law-case dtypes law-case on-matrix)
         (only-in "private/svm-data.rkt" kernels svm-fit)
         (only-in "private/svr-data.rkt" dyadic-regression svr-result->svm-fit))

(define-values (rows targets) (dyadic-regression 300 4 5))

(define C 1.0)
(define epsilon 0.1)
(define tol 1e-3)

(define (fitted dt kernel gamma #:y [y targets] #:by [by 1])
  (define X (on-matrix rows dt))
  (define r
    (svr-fit X
             (on-vector (map (lambda (v) (* by v)) y) dt)
             #:kernel kernel
             #:gamma gamma
             #:C (* by C)
             #:epsilon (* by epsilon)
             #:tol (* by tol)))
  (values (svr-result->svm-fit r) (device-vector->list (svr-predict r X))))

(define (times by xs)
  (map (lambda (v) (* by v)) xs))

(test-gpu "scaling y, epsilon, C and tol by a power of two scales the fit exactly"
  (for* ([dt (in-list dtypes)]
         [kernel (in-list kernels)])
    (define-values (base-fit base-predictions) (fitted dt kernel 'scale))
    (match-define (struct* svm-fit ([gamma g] [support support] [n-iter n-iter] [dual dual] [b b]))
      base-fit)
    (for ([s (in-list '(-3 4))])
      (test-case (format "~a ~a 2^~a" dt kernel s)
        (define by (expt 2.0 s))
        (define-values (scaled-fit scaled-predictions) (fitted dt kernel g #:by by))
        (match-define (struct* svm-fit
                               ([support scaled-support] [n-iter scaled-n-iter]
                                                         [dual scaled-dual]
                                                         [b scaled-b]))
          scaled-fit)
        (law-case "Y1"
          (check-equal? scaled-support support)
          (check-equal? scaled-n-iter n-iter)
          (check-equal? scaled-dual (times by dual))
          (check-equal? scaled-b (* by b))
          (check-equal? scaled-predictions (times by base-predictions)))))))

(define shift-bounds (hash 'linear 0.0042 'poly 0.0061 'rbf 0.0017))

(test-gpu "shifting y by c shifts the predictions by c, within tolerance"
  (for* ([dt (in-list dtypes)]
         [kernel (in-list '(linear poly rbf))])
    (define-values (base-fit base-predictions) (fitted dt kernel 'scale))
    (match-define (struct* svm-fit ([gamma g])) base-fit)
    (for ([c (in-list '(0.5 64.0))])
      (test-case (format "~a ~a c ~a" dt kernel c)
        (define-values (_ shifted) (fitted dt kernel g #:y (map (lambda (v) (+ v c)) targets)))
        (check-law-case "Y2"
                        (worst (map (lambda (p) (- p c)) shifted) base-predictions)
                        (hash-ref shift-bounds kernel))))))
