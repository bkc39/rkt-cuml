#lang racket/base

(require (only-in cuml exn:fail:cuml?)
         (only-in cuml/svm
                  svc-decision-function
                  svc-fit
                  svc-result
                  svc-result?
                  svr-fit
                  svr-predict
                  svr-result
                  svr-result?)
         (only-in racket/list first)
         (only-in racket/match match match-define struct*)
         (only-in racket/math exact-floor)
         (only-in racket/string string-prefix?)
         (only-in rackunit check-pred check-true)
         (only-in raft device-matrix->list* device-vector->list)
         (only-in threading ~>)
         (only-in "blob-data.rkt" normal-source uniform-source)
         (only-in "common-data.rkt" on-vector)
         (only-in "cuml-error.rkt" raised)
         (only-in "linear-data.rkt" dtypes on-matrix))

(provide (struct-out encoding)
         (struct-out svm-case)
         (struct-out svm-fit)
         alternating-weights
         case-fit
         check-refused
         decisions
         dyadic
         dyadic-blobs
         dyadic-regression
         encoded-labels
         fresh-rows
         kernels
         kkt-cases
         label-encodings
         result->svm-fit
         svr-kkt-cases
         svr-weighted-cases
         symbols-encoding
         weighted-cases)

(struct svm-case (name X y w C kernel dtype gamma epsilon))

(define (check-refused prefix thunk)
  (define e (raised thunk))
  (check-pred exn:fail:cuml? e prefix)
  (when (exn? e)
    (check-true (string-prefix? (exn-message e) prefix) (exn-message e))))

(struct svm-fit (sv support dual b classes n-support n-iter kernel gamma degree coef0) #:transparent)

(define kernels '(linear poly rbf sigmoid))

(struct encoding (name classes device))

(define symbols-encoding (encoding 'symbols '(no yes) #f))

(define label-encodings
  (list (encoding 'reals '(0 1) #f)
        (encoding 'three-seven '(3 7) #f)
        (encoding 'strings '("no" "yes") #f)
        symbols-encoding
        (encoding 'int32 '(0 1) 'int32)
        (encoding 'int64 '(3 7) 'int64)
        (encoding 'float32 '(0 1) 'float32)
        (encoding 'float64 '(-1 1) 'float64)))

(define (encoded-labels enc codes)
  (match-define (struct* encoding ([classes (list lo hi)] [device device])) enc)
  (define labels
    (for/list ([v (in-list codes)])
      (if (zero? v) lo hi)))
  (if device
      (on-vector labels device)
      labels))

(define dyadic-step (expt 2 -6))

(define (dyadic v)
  (* dyadic-step (~> v inexact->exact (/ dyadic-step) round)))

(define (dyadic-blobs n d seed #:sep [sep 3/2] #:flip [flip 1/20])
  (define next (normal-source seed))
  (define coin (uniform-source (+ seed 7919)))
  (define shift (/ sep (sqrt d)))
  (for/lists (rows labels #:result (values rows labels))
             ([_ (in-range n)])
             (define label (if (< (coin) 0.5) 0 1))
             (define row
               (for/list ([_ (in-range d)])
                 (dyadic (+ (next) (* shift (- (* 2 label) 1))))))
             (values row
                     (if (< (coin) flip)
                         (- 1 label)
                         label))))

(define (fresh-rows n d seed)
  (define-values (rows _labels) (dyadic-blobs n d (+ seed 1000003)))
  rows)

(define (dyadic-regression n d seed)
  (define next (normal-source seed))
  (define direction
    (for/list ([_ (in-range d)])
      (next)))
  (for/lists (rows targets #:result (values rows targets))
             ([_ (in-range n)])
             (define row
               (for/list ([_ (in-range d)])
                 (dyadic (next))))
             (define wave (sin (for/sum ([x (in-list row)] [w (in-list direction)]) (* x w))))
             (values row (dyadic (+ wave (/ (first row) 2) (* 0.3 (next)))))))

(define law-shapes '((120 3) (300 4)))
(define law-seeds '(1 2 3))
(define law-penalties '(1/10 1 10))
(define svr-epsilons '(0 1/10 1/2))

(define (grid-cases data weights-of epsilons tag)
  (for*/list ([dt (in-list dtypes)]
              [kernel (in-list kernels)]
              [shape (in-list law-shapes)]
              [seed (in-list law-seeds)]
              [C (in-list law-penalties)]
              [epsilon (in-list epsilons)])
    (match-define (list n d) shape)
    (define-values (X y) (data n d (+ seed (* 31 n))))
    (svm-case (format "~a ~a ~a ~ax~a seed ~a C ~a~a"
                      tag
                      dt
                      kernel
                      n
                      d
                      seed
                      C
                      (if epsilon
                          (format " epsilon ~a" epsilon)
                          ""))
              X
              y
              (weights-of seed n)
              C
              kernel
              dt
              'scale
              epsilon)))

(define (unweighted _seed _n)
  #f)

(define dyadic-weights #(0 1/2 1 2))

(define (drawn-weights seed n)
  (define pick (uniform-source (+ seed 4049)))
  (for/list ([_ (in-range n)])
    (vector-ref dyadic-weights (min 3 (exact-floor (* 4 (pick)))))))

(define (alternating-weights n)
  (for/list ([i (in-range n)])
    (if (even? i) 1.0 2.0)))

(define (kkt-cases)
  (grid-cases dyadic-blobs unweighted '(#f) "kkt"))

(define (weighted-cases)
  (grid-cases dyadic-blobs drawn-weights '(#f) "weighted"))

(define (svr-kkt-cases)
  (grid-cases dyadic-regression unweighted svr-epsilons "svr kkt"))

(define (svr-weighted-cases)
  (grid-cases dyadic-regression drawn-weights '(1/10) "svr weighted"))

(define (case-fit c #:tol [tol 1e-3] #:cache-size [cache-size 1024.0])
  (match-define (struct* svm-case
                         ([X rows] [y y]
                                   [w w]
                                   [C C]
                                   [kernel kernel]
                                   [dtype dt]
                                   [gamma gamma]
                                   [epsilon epsilon]))
    c)
  (define X (on-matrix rows dt))
  (define weights (on-vector (and w (map exact->inexact w)) dt))
  (if epsilon
      (svr-fit X
               (on-vector (map exact->inexact y) dt)
               #:sample-weight weights
               #:kernel kernel
               #:gamma gamma
               #:C (exact->inexact C)
               #:epsilon (exact->inexact epsilon)
               #:tol tol
               #:cache-size cache-size)
      (svc-fit X
               y
               #:sample-weight weights
               #:kernel kernel
               #:gamma gamma
               #:C (exact->inexact C)
               #:tol tol
               #:cache-size cache-size)))

(define (fitted-parts sv support dual b classes n-support n-iter kernel gamma degree coef0)
  (match-define (list coefficients) (device-matrix->list* dual))
  (match-define (list intercept) (device-vector->list b))
  (svm-fit (device-matrix->list* sv)
           (device-vector->list support)
           coefficients
           intercept
           classes
           n-support
           n-iter
           kernel
           gamma
           degree
           coef0))

(define (result->svm-fit r)
  (match r
    [(struct* svc-result
              ([support-vectors sv] [support support]
                                    [dual-coef dual]
                                    [intercept b]
                                    [classes classes]
                                    [n-support n-support]
                                    [n-iter n-iter]
                                    [kernel kernel]
                                    [gamma gamma]
                                    [degree degree]
                                    [coef0 coef0]))
     (fitted-parts sv support dual b classes n-support n-iter kernel gamma degree coef0)]
    [(struct* svr-result
              ([support-vectors sv] [support support]
                                    [dual-coef dual]
                                    [intercept b]
                                    [n-support n-support]
                                    [n-iter n-iter]
                                    [kernel kernel]
                                    [gamma gamma]
                                    [degree degree]
                                    [coef0 coef0]))
     (fitted-parts sv support dual b #f n-support n-iter kernel gamma degree coef0)]))

(define (decisions r X)
  (device-vector->list (if (svr-result? r)
                           (svr-predict r X)
                           (svc-decision-function r X))))
