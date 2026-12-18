#lang racket/base

(require (only-in cuml/svm
                  svc-fit
                  svc-multiclass-result-class-weight
                  svc-multiclass-result-estimators
                  svc-result?)
         (only-in racket/flonum flsingle)
         (only-in rackunit check-equal? test-case)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" on-vector)
         (only-in "private/linear-data.rkt" dtypes law-case on-matrix)
         (only-in "private/svm-data.rkt" dyadic-blobs kernels result->svm-fit)
         (only-in "private/svm-multiclass.rkt" balanced-rationals folded law-blobs multipliers-of))

(define (fits r)
  (if (svc-result? r)
      (list (result->svm-fit r))
      (map result->svm-fit (svc-multiclass-result-estimators r))))

(define (narrow dt v)
  (if (eq? dt 'float32)
      (flsingle v)
      v))

(define (data k)
  (if (= k 2)
      (dyadic-blobs 120 3 7)
      (law-blobs k)))

(define (stepped n)
  (for/list ([i (in-range n)])
    (vector-ref #(0.25 1.0 1.5 3.0) (modulo (* 5 i) 4))))

(test-gpu "'balanced weights are n over k times the class count"
  (for* ([dt (in-list dtypes)]
         [k (in-list '(3 5))])
    (define-values (rows labels) (data k))
    (test-case (format "~a k ~a" dt k)
      (check-equal? (svc-multiclass-result-class-weight
                     (svc-fit (on-matrix rows dt) labels #:kernel 'linear #:class-weight 'balanced))
                    (for/list ([q (in-list (balanced-rationals labels k))])
                      (narrow dt (real->double-flonum q)))))))

(define (hash-of k)
  (for/hash ([c (in-range k)]
             #:unless (= c 1))
    (values c (* 0.75 (+ c 1)))))

(test-gpu "a class-weight hash is the sample weights it folds to"
  (for* ([dt (in-list dtypes)]
         [k (in-list '(2 3))]
         [kernel (in-list kernels)]
         [cw (in-list (list (hash-of k) 'balanced))]
         [weighted? (in-list '(#f #t))])
    (define-values (rows labels) (data k))
    (define X (on-matrix rows dt))
    (define w (and weighted? (stepped (length rows))))
    (define multipliers
      (if (hash? cw)
          (multipliers-of cw k)
          (for/list ([q (in-list (balanced-rationals labels k))])
            (narrow dt (real->double-flonum q)))))
    (test-case (format "~a k ~a ~a ~a weighted ~a" dt k kernel cw weighted?)
      (law-case "a class-weight hash is the sample weights it folds to"
        (check-equal?
         (fits (svc-fit X labels #:kernel kernel #:class-weight cw #:sample-weight (on-vector w dt)))
         (fits (svc-fit X
                        labels
                        #:kernel kernel
                        #:sample-weight
                        (on-vector (folded (or w (map (lambda (_) 1.0) labels)) labels multipliers dt)
                                   dt))))))))

(test-gpu "class weights times 2^j with C times 2^-j give the same fit"
  (for* ([dt (in-list dtypes)]
         [k (in-list '(2 3))]
         [kernel (in-list kernels)]
         [j (in-list '(2 -3))])
    (define-values (rows labels) (data k))
    (define X (on-matrix rows dt))
    (define base
      (for/hash ([c (in-range k)])
        (values c (* 0.75 (+ c 1)))))
    (define scaled
      (for/hash ([(c v) (in-hash base)])
        (values c (* v (expt 2.0 j)))))
    (test-case (format "~a k ~a ~a j ~a" dt k kernel j)
      (law-case "class weights times 2^j with C times 2^-j give the same fit"
        (check-equal?
         (fits
          (svc-fit X labels #:kernel kernel #:gamma 0.5 #:class-weight scaled #:C (expt 2.0 (- j))))
         (fits (svc-fit X labels #:kernel kernel #:gamma 0.5 #:class-weight base)))))))

(test-gpu "class weights of 1 are no class weights"
  (for* ([dt (in-list dtypes)]
         [k (in-list '(2 3))]
         [kernel (in-list kernels)])
    (define-values (rows labels) (data k))
    (define X (on-matrix rows dt))
    (test-case (format "~a k ~a ~a" dt k kernel)
      (law-case "class weights of 1 are no class weights"
        (check-equal? (fits (svc-fit X
                                     labels
                                     #:kernel kernel
                                     #:class-weight (for/hash ([c (in-range k)])
                                                      (values c 1))))
                      (fits (svc-fit X labels #:kernel kernel)))))))
