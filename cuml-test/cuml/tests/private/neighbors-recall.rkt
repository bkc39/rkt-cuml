#lang racket/base

(require (only-in cuml with-native-models)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-result-index)
         (only-in racket/flonum flvector-ref for/flvector in-flvector)
         (only-in racket/match match-define)
         (only-in racket/sequence sequence->list)
         (only-in rackunit check-true)
         (only-in raft device-matrix->list* list*->device-matrix)
         (only-in "linear-data.rkt" law-case)
         (only-in "neighbors-calls.rkt" keyword-call))

(provide bars
         check-recall-bars
         configs
         exact-distances
         recall
         recall-k)

(define recall-k 10)

(define configs
  '((d ivfflat ()) (f ivfflat ((#:nlist . 16) (#:nprobe . 4)))
                   (p ivfpq ())
                   (q ivfpq ((#:nlist . 16) (#:nprobe . 8)))))

(define bars
  #hash(((digits euclidean) . #hasheq((d . 0.95) (f . 0.96) (p . 0.95) (q . 0.96)))
        ((digits cosine) . #hasheq((d . 0.94) (f . 0.96) (p . 0.91) (q . 0.91)))
        ((digits inner-product) . #hasheq((d . 0.83) (f . 0.90) (p . 0.92) (q . 0.96)))
        ((uniform euclidean) . #hasheq((d . 0.68) (f . 0.75) (p . 0.76) (q . 0.89)))
        ((clustered euclidean) . #hasheq((d . 0.99) (f . 0.99) (p . 0.88) (q . 0.89)))
        ((normal euclidean) . #hasheq((d . 0.79) (f . 0.89) (p . 0.88) (q . 0.93)))))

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

(define (exact-distances X Q metric)
  (define xs (map row->flvector X))
  (define norms (map (lambda (x) (sqrt (dot x x))) xs))
  (for/vector ([q (in-list Q)])
    (define fq (row->flvector q))
    (define qn (sqrt (dot fq fq)))
    (for/flvector #:length (length xs)
                  ([x (in-list xs)] [xn (in-list norms)])
                  (case metric
                    [(euclidean) (squared-distance fq x)]
                    [(cosine) (- 1.0 (/ (dot fq x) (* qn xn)))]
                    [else (- (dot fq x))]))))

(define (kth row k)
  (list-ref (sort (sequence->list (in-flvector row)) <) (sub1 k)))

(define (recall E I-rows k)
  (define per-row
    (for/list ([row (in-vector E)]
               [I (in-list I-rows)])
      (define e-k (kth row k))
      (define hits
        (for/sum ([j (in-list I)])
                 (if (<= (flvector-ref row j) (+ e-k (* 1e-6 (abs e-k)) 1e-9)) 1 0)))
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
  (define X-matrix (list*->device-matrix X #:dtype 'float32))
  (define Q-matrix (list*->device-matrix Q #:dtype 'float32))
  (for ([config (in-list configs)])
    (match-define (list name method kws) config)
    (define bar (hash-ref (hash-ref bars (list data metric)) name))
    (law-case (format "~a ~a ~a" data metric name)
      (for ([build (in-range builds)])
        (define r (build-recall X-matrix Q-matrix E metric method kws))
        (check-true (>= r bar) (format "build ~a: recall ~a below the bar ~a" build r bar))))))
