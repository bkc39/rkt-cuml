#lang racket/base

(require (only-in cuml/svm
                  svc-decision-function
                  svc-fit
                  svc-multiclass-result-classes
                  svc-multiclass-result-estimators
                  svc-predict)
         (only-in racket/flonum fl* fl+ fl- fl/ flabs flsingle)
         (only-in racket/match match match-define struct*)
         (only-in rackunit check-equal? test-case)
         (only-in raft device-matrix->list* device-vector->list)
         (only-in "common-data.rkt" on-vector)
         (only-in "linear-data.rkt" law-case on-matrix)
         (only-in "svm-data.rkt"
                  dyadic-multiclass-blobs
                  fresh-rows
                  gram-case
                  gram-rows
                  gram-source
                  kernels
                  result->svm-fit
                  svm-case-X
                  svm-fit
                  svm-fit-support)
         (only-in "svm-precomputed.rkt" check-gram-exact))

(provide balanced-rationals
         check-gram-pairs
         check-referees
         check-subfits
         first-argmax
         folded
         law-blobs
         law-hash
         multipliers-of
         ovr-decision-referee
         pair-rows
         problems-of
         subset-case)

(define (narrow dt v)
  (if (eq? dt 'float32)
      (flsingle v)
      v))

(define (problems-of k shape)
  (if (eq? shape 'ovo)
      (for*/list ([i (in-range k)]
                  [j (in-range (add1 i) k)])
        (cons i j))
      (for/list ([c (in-range k)])
        (cons -1 c))))

(define (ovr-decision-referee decisions k)
  (define columns (list->vector (map list->vector decisions)))
  (define m
    (if (zero? (vector-length columns))
        0
        (vector-length (vector-ref columns 0))))
  (define pairs
    (for*/list ([j (in-range 1 k)]
                [i (in-range j)])
      (cons i j)))
  (define in-order
    (sort pairs (lambda (a b) (< (+ (* k (car a)) (cdr a)) (+ (* k (car b)) (cdr b))))))
  (for/list ([r (in-range m)])
    (define votes (make-vector k 0.0))
    (define sums (make-vector k 0.0))
    (for ([pair (in-list in-order)]
          [e (in-naturals)])
      (match-define (cons i j) pair)
      (define v (vector-ref (vector-ref columns e) r))
      (vector-set! sums i (fl- (vector-ref sums i) v))
      (vector-set! sums j (fl+ (vector-ref sums j) v))
      (define won (if (>= v 0.0) j i))
      (vector-set! votes won (fl+ (vector-ref votes won) 1.0)))
    (for/list ([vote (in-vector votes)]
               [s (in-vector sums)])
      (fl+ vote (fl/ s (fl* 3.0 (fl+ (flabs s) 1.0)))))))

(define (first-argmax row)
  (for/fold ([best 0]
             [top (car row)]
             #:result best)
            ([v (in-list row)]
             [c (in-naturals)])
    (if (> v top)
        (values c v)
        (values best top))))

(define (pair-rows labels problem)
  (match-define (cons negative positive) problem)
  (for/list ([l (in-list labels)]
             [i (in-naturals)]
             #:when (or (= negative -1) (= l negative) (= l positive)))
    i))

(define (folded w codes multipliers dt)
  (for/list ([wi (in-list w)]
             [c (in-list codes)])
    (define given (narrow dt (real->double-flonum wi)))
    (if multipliers
        (narrow dt (fl* given (list-ref multipliers c)))
        given)))

(define (subset-case rows labels w multipliers problem dt)
  (define index (pair-rows labels problem))
  (define (pick xs)
    (for/list ([i (in-list index)])
      (list-ref xs i)))
  (define sub-labels (pick labels))
  (values (pick rows)
          (for/list ([l (in-list sub-labels)])
            (if (= l (cdr problem)) 1 0))
          (and (or w multipliers)
               (folded (pick (or w (map (lambda (_) 1) labels))) sub-labels multipliers dt))))

(define (balanced-rationals labels k)
  (define n (length labels))
  (for/list ([c (in-range k)])
    (/ n (* k (for/sum ([l (in-list labels)]) (if (= l c) 1 0))))))

(define (law-blobs k)
  (match k
    [3 (dyadic-multiclass-blobs 120 3 3 31)]
    [5 (dyadic-multiclass-blobs 150 3 5 37)]))

(define (cycle-weights n)
  (for/list ([i (in-range n)])
    (vector-ref #(0.5 1.0 2.0 1.5) (modulo (* 7 i) 4))))

(define (law-hash k)
  (for/hash ([c (in-range 0 k 2)]
             [v (in-cycle (in-list '(0.5 3.0 1.25)))])
    (values c v)))

(define (multipliers-of cw k)
  (and cw
       (for/list ([c (in-range k)])
         (real->double-flonum (hash-ref cw c 1.0)))))

(define weightings '(none weights hash weights+hash))

(define subfit-grid
  (for*/list ([k (in-list '(3 5))]
              [kernel (in-list kernels)]
              [shape (in-list '(ovo ovr))]
              [weighting (in-list weightings)])
    (list k kernel shape weighting)))

(define (reference-fit rows labels w multipliers problem dt kernel)
  (define-values (sub-rows sub-labels sub-w) (subset-case rows labels w multipliers problem dt))
  (define index (list->vector (pair-rows labels problem)))
  (define fit
    (result->svm-fit (svc-fit (on-matrix sub-rows dt)
                              sub-labels
                              #:sample-weight (on-vector sub-w dt)
                              #:kernel kernel)))
  (struct-copy svm-fit
               fit
               [support
                (for/list ([s (in-list (svm-fit-support fit))])
                  (vector-ref index s))]))

(define (check-subfits dt #:part part #:of parts)
  (for ([row (in-list subfit-grid)]
        [j (in-naturals)]
        #:when (= (modulo j parts) (sub1 part)))
    (match-define (list k kernel shape weighting) row)
    (define-values (rows labels) (law-blobs k))
    (define w (and (memq weighting '(weights weights+hash)) (cycle-weights (length rows))))
    (define cw (and (memq weighting '(hash weights+hash)) (law-hash k)))
    (test-case (format "~a k ~a ~a ~a ~a" dt k kernel shape weighting)
      (define m
        (svc-fit (on-matrix rows dt)
                 labels
                 #:kernel kernel
                 #:decision-function-shape shape
                 #:sample-weight (on-vector w dt)
                 #:class-weight cw))
      (law-case "each binary fit is the binary fit of its rows, bit for bit"
        (check-equal? (map result->svm-fit (svc-multiclass-result-estimators m))
                      (for/list ([problem (in-list (problems-of k shape))])
                        (reference-fit rows labels w (multipliers-of cw k) problem dt kernel)))))))

(define (transposed columns)
  (apply map list columns))

(define (check-referees dt)
  (for* ([k (in-list '(3 5))]
         [kernel (in-list kernels)]
         [shape (in-list '(ovo ovr))])
    (define-values (rows labels) (law-blobs k))
    (define probe (on-matrix (fresh-rows 200 3 k) dt))
    (test-case (format "~a k ~a ~a ~a" dt k kernel shape)
      (define m (svc-fit (on-matrix rows dt) labels #:kernel kernel #:decision-function-shape shape))
      (define per
        (for/list ([e (in-list (svc-multiclass-result-estimators m))])
          (device-vector->list (svc-decision-function e probe))))
      (define got (device-matrix->list* (svc-decision-function m probe)))
      (if (eq? shape 'ovo)
          (law-case "the one-vs-one decision is the vote and confidence of the binary decisions"
            (check-equal? got (ovr-decision-referee per k)))
          (law-case "the one-vs-rest decision is each class's binary decision"
            (check-equal? got (transposed per))))
      (law-case "predict is the first largest column"
        (check-equal? (svc-predict m probe)
                      (for/list ([row (in-list got)])
                        (list-ref (svc-multiclass-result-classes m) (first-argmax row))))))))

(define (coarse rows)
  (for/list ([row (in-list rows)])
    (for/list ([v (in-list row)])
      (/ (round (* 16 v)) 16))))

(define (gram-parts e)
  (match-define (struct* svm-fit ([support s] [dual d] [b b] [n-support n] [n-iter it]))
    (result->svm-fit e))
  (list s d b n it))

(define (check-gram-pairs dt)
  (define-values (drawn labels) (dyadic-multiclass-blobs 90 3 3 41))
  (define rows (coarse drawn))
  (define c (gram-case "multiclass gram" rows labels dt))
  (check-gram-exact c)
  (define fresh (fresh-rows 200 3 (length rows)))
  (define G (on-matrix (svm-case-X c) dt))
  (define G-test (on-matrix (gram-rows (gram-source rows 'linear 1 3 0) fresh) dt))
  (for ([shape (in-list '(ovo ovr))])
    (test-case (format "~a ~a" dt shape)
      (define p (svc-fit G labels #:kernel 'precomputed #:decision-function-shape shape))
      (define l (svc-fit (on-matrix rows dt) labels #:kernel 'linear #:decision-function-shape shape))
      (law-case "a precomputed linear Gram fits each pair as the linear kernel does"
        (check-equal? (map gram-parts (svc-multiclass-result-estimators p))
                      (map gram-parts (svc-multiclass-result-estimators l)))
        (check-equal? (svc-predict p G-test) (svc-predict l (on-matrix fresh dt)))
        (check-equal? (device-matrix->list* (svc-decision-function p G-test))
                      (device-matrix->list* (svc-decision-function l (on-matrix fresh dt))))))))
