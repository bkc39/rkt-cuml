#lang racket/base

(require (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-params
                  nearest-neighbors-result-effective-metric
                  nearest-neighbors-result-effective-p
                  nearest-neighbors-result-fit-method
                  nearest-neighbors-result-index
                  nearest-neighbors-result-n-features-in
                  nearest-neighbors-result-n-neighbors
                  nearest-neighbors-result-n-samples-fit
                  nearest-neighbors-result-X)
         (only-in rackunit check-equal? test-case)
         (only-in raft dtype list*->device-matrix shape)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/linear-data.rkt" dtypes))

(define rows
  (for/list ([i (in-range 20)])
    (list (* 0.5 (modulo (* 7 i) 13)) (* 0.25 (modulo (* 5 i) 11)) (* 0.125 i) 1.0)))

(test-case "the defaults are Python cuML's brute-force defaults"
  (check-equal? (nearest-neighbors-params)
                #hasheq((n-neighbors . 5) (algorithm . auto)
                                         (metric . euclidean)
                                         (p . 2)
                                         (nlist . 8)
                                         (nprobe . #f)
                                         (M . #f)
                                         (n-bits . 8))))

(test-gpu "the result's fields, and the shapes and dtypes of a search"
  (for ([dt (in-list dtypes)])
    (test-case (format "~a" dt)
      (define X (list*->device-matrix rows #:dtype dt))
      (define r (nearest-neighbors-fit X #:n-neighbors 3 #:algorithm 'brute))
      (check-equal? (dtype (nearest-neighbors-result-X r)) 'float32)
      (check-equal? (shape (nearest-neighbors-result-X r)) '(20 4))
      (check-equal? (nearest-neighbors-result-n-samples-fit r) 20)
      (check-equal? (nearest-neighbors-result-n-features-in r) 4)
      (check-equal? (nearest-neighbors-result-n-neighbors r) 3)
      (check-equal? (nearest-neighbors-result-effective-metric r) 'euclidean)
      (check-equal? (nearest-neighbors-result-effective-p r) #f)
      (check-equal? (nearest-neighbors-result-fit-method r) 'brute)
      (check-equal? (nearest-neighbors-result-index r) #f)
      (define-values (D I)
        (nearest-neighbors-kneighbors r (list*->device-matrix (list (car rows)) #:dtype dt)))
      (check-equal? (map dtype (list D I)) '(float32 int64))
      (check-equal? (map shape (list D I)) '((1 3) (1 3)))
      (define-values (D₀ I₀) (nearest-neighbors-kneighbors r #:n-neighbors 19))
      (check-equal? (map shape (list D₀ I₀)) '((20 19) (20 19))))))

(test-gpu "minkowski at p 1, 2 and +inf.0 is rewritten, elsewhere it keeps p as a flonum"
  (define X (list*->device-matrix rows #:dtype 'float32))
  (for ([p (in-list '(1 2 +inf.0 3 3/2))]
        [metric (in-list '(manhattan euclidean chebyshev minkowski minkowski))]
        [effective-p (in-list '(#f #f #f 3.0 1.5))])
    (define r (nearest-neighbors-fit X #:metric 'minkowski #:p p))
    (check-equal? (nearest-neighbors-result-effective-metric r) metric)
    (check-equal? (nearest-neighbors-result-effective-p r) effective-p))
  (check-equal?
   (nearest-neighbors-result-effective-p (nearest-neighbors-fit X #:metric 'cosine #:p 3))
   #f))
