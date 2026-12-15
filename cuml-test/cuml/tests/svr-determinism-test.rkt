#lang racket/base

(require (only-in cuml/svm svr-fit svr-predict)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? test-case)
         (only-in raft device-vector->list)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" on-vector)
         (only-in "private/linear-data.rkt" dtypes law-case on-matrix)
         (only-in "private/svm-data.rkt"
                  dyadic-regression
                  fresh-rows
                  kernels
                  result->svm-fit
                  svm-case)
         (only-in "private/svr-oracle.rkt" check-svr-kkt))

(define-values (big-rows big-targets) (dyadic-regression 5000 10 9))

(test-gpu "three 5000×10 fits in one process are bit-identical"
  (for* ([dt (in-list dtypes)]
         [kernel (in-list '(linear rbf))])
    (test-case (format "~a ~a" dt kernel)
      (define X (on-matrix big-rows dt))
      (define y (on-vector big-targets dt))
      (match-define (list first-fit second-fit third-fit)
        (for/list ([_ (in-range 3)])
          (result->svm-fit (svr-fit X y #:kernel kernel))))
      (law-case "D1"
        (check-equal? second-fit first-fit)
        (check-equal? third-fit first-fit)))))

(define-values (rows targets) (dyadic-regression 300 4 4))
(define probe (fresh-rows 200 4 4))

(define (fit dt kernel #:cache-size [cache 1024.0])
  (svr-fit (on-matrix rows dt) (on-vector targets dt) #:kernel kernel #:cache-size cache))

(test-gpu "a cache that holds the kernel leaves the fit bit for bit as it was"
  (for* ([dt (in-list dtypes)]
         [kernel (in-list kernels)])
    (test-case (format "~a ~a" dt kernel)
      (match-define (list middle large)
        (for/list ([cache (in-list '(1024.0 4096.0))])
          (result->svm-fit (fit dt kernel #:cache-size cache))))
      (law-case "D2"
        (check-equal? large middle)))))

(test-gpu "a small cache changes the path, and the fit still passes K"
  (for* ([dt (in-list dtypes)]
         [kernel (in-list kernels)]
         [cache (in-list '(1.0 100.0))])
    (test-case (format "~a ~a cache ~a" dt kernel cache)
      (define c (svm-case (format "cache ~a" cache) rows targets #f 1 kernel dt 'scale 1/10))
      (check-svr-kkt c (result->svm-fit (fit dt kernel #:cache-size cache))))))

(test-gpu "predicting twice gives bit-identical results"
  (for* ([dt (in-list dtypes)]
         [kernel (in-list kernels)])
    (test-case (format "~a ~a" dt kernel)
      (define r (fit dt kernel))
      (define P (on-matrix probe dt))
      (law-case "D3"
        (check-equal? (device-vector->list (svr-predict r P))
                      (device-vector->list (svr-predict r P)))))))
