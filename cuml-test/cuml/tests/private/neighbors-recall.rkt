#lang racket/base

(require (only-in cuml with-native-models)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-result-index)
         (only-in racket/flonum flvector-ref for/flvector in-flvector)
         (only-in racket/list count)
         (only-in racket/match match-define)
         (only-in racket/sequence sequence->list)
         (only-in rackunit check-true)
         (only-in raft device-matrix->list*)
         (only-in "linear-data.rkt" law-case)
         (only-in "neighbors-calls.rkt" keyword-call on))

(provide check-recall-bars)

(define recall-k 10)

(define recall-configs
  (list '(flat-default ivfflat ())
        '(flat-16-4 ivfflat ((#:nlist . 16) (#:nprobe . 4)))
        '(pq-default ivfpq ())
        '(pq-16-8 ivfpq ((#:nlist . 16) (#:nprobe . 8)))))

(define bar-rows
  (list '((digits euclidean) 0.95 0.96 0.95 0.96)
        '((digits cosine) 0.94 0.96 0.91 0.91)
        '((digits inner-product) 0.83 0.90 0.92 0.96)
        '((uniform euclidean) 0.68 0.75 0.76 0.89)
        '((clustered euclidean) 0.99 0.99 0.88 0.89)
        '((normal euclidean) 0.79 0.89 0.88 0.93)))

(define bars
  (for/hash ([row (in-list bar-rows)])
    (match-define (cons key row-bars) row)
    (values key
            (for/hasheq ([config (in-list recall-configs)]
                         [bar (in-list row-bars)])
              (values (car config) bar)))))

(define (row->flvector row)
  (for/flvector #:length (length row) ([v (in-list row)]) (exact->inexact v)))

(define (dot a b)
  (for/fold ([s 0.0])
            ([x (in-flvector a)]
             [y (in-flvector b)])
    (+ s (* x y))))

(define (squared-distance a b)
  (for/fold ([s 0.0])
            ([x (in-flvector a)]
             [y (in-flvector b)])
    (define δ (- x y))
    (+ s (* δ δ))))

(define (norm x)
  (sqrt (dot x x)))

(define metric-distances
  (hasheq 'euclidean (lambda (q x _qn _xn) (squared-distance q x))
          'cosine (lambda (q x qn xn) (- 1.0 (/ (dot q x) (* qn xn))))
          'inner-product (lambda (q x _qn _xn) (- (dot q x)))))

(define (exact-distances X Q metric)
  (define distance (hash-ref metric-distances metric))
  (define xs (map row->flvector X))
  (define norms (map norm xs))
  (for/vector ([q (in-list Q)])
    (define fq (row->flvector q))
    (define qn (norm fq))
    (for/flvector #:length (length xs)
                  ([x (in-list xs)]
                   [xn (in-list norms)])
      (distance fq x qn xn))))

(define (kth row k)
  (list-ref (sort (sequence->list (in-flvector row)) <) (sub1 k)))

(define (recall E I-rows k)
  (define per-row
    (for/list ([row (in-vector E)]
               [I (in-list I-rows)])
      (define e-k (kth row k))
      (define hits (count (lambda (j) (<= (flvector-ref row j) (+ e-k (* 1e-6 (abs e-k)) 1e-9))) I))
      (/ hits (exact->inexact k))))
  (/ (apply + per-row) (length per-row)))

(define (build-recall X-matrix Q-matrix E metric method kws)
  (define r
    (keyword-call
     nearest-neighbors-fit
     (list* (cons '#:algorithm method) (cons '#:metric metric) (cons '#:n-neighbors recall-k) kws)
     X-matrix))
  (with-native-models ([index (nearest-neighbors-result-index r)])
                      (define-values (_D I) (nearest-neighbors-kneighbors r Q-matrix))
                      (recall E (device-matrix->list* I) recall-k)))

(define (check-recall-bars data X Q metric #:builds [builds 3])
  (define E (exact-distances X Q metric))
  (define X-matrix (on X 'float32))
  (define Q-matrix (on Q 'float32))
  (for ([config (in-list recall-configs)])
    (match-define (list name method kws) config)
    (define bar (hash-ref (hash-ref bars (list data metric)) name))
    (law-case (format "~a ~a ~a" data metric name)
      (for ([build (in-range builds)])
        (define r (build-recall X-matrix Q-matrix E metric method kws))
        (check-true (>= r bar) (format "build ~a: recall ~a below the bar ~a" build r bar))))))
