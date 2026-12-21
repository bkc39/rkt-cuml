#lang racket/base

(require (only-in cuml/neighbors nearest-neighbors-fit nearest-neighbors-kneighbors)
         (only-in racket/list check-duplicates take)
         (only-in racket/match match)
         (only-in rackunit check-equal? check-true)
         (only-in raft device-matrix->list* list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/linear-data.rkt" law-case)
         (only-in "private/neighbors-calls.rkt" keyword-call)
         (only-in "private/neighbors-data.rkt"
                  case-rows
                  ncase-d
                  ncase-name
                  ncase-seed
                  referee-cases
                  seeded
                  uniform-rows)
         (only-in "private/neighbors-oracle.rkt" check-rows descending? exact-terms ratio-of))

(define ivf-metrics '(euclidean sqeuclidean cosine inner-product))

(define (cases)
  (for/list ([c (in-list (referee-cases))]
             #:when (and (= (ncase-seed c) 1) (< (ncase-d c) 64)))
    c))

(define (searched X Q metric k kws)
  (define r
    (keyword-call nearest-neighbors-fit
                  (list* (cons '#:metric metric) (cons '#:n-neighbors k) kws)
                  (list*->device-matrix X #:dtype 'float32)))
  (define-values (D I)
    (nearest-neighbors-kneighbors r (and Q (list*->device-matrix Q #:dtype 'float32))))
  (values (device-matrix->list* D) (device-matrix->list* I)))

(test-gpu "ivfflat probing every list satisfies the set and value laws, with X and without"
  (for* ([c (in-list (cases))]
         [metric (in-list ivf-metrics)]
         [nlist (in-list '(1 8))])
    (define-values (X Q) (case-rows c metric))
    (define kws `((#:algorithm . ivfflat) (#:nlist . ,nlist) (#:nprobe . ,(* 2 nlist))))
    (law-case (format "~a ~a nlist ~a" metric (ncase-name c) nlist)
      (define-values (D I) (searched X Q metric 7 kws))
      (check-rows metric (exact-terms metric X Q) D I 7 #:name "query")
      (define self-X (take X 120))
      (define-values (D₀ I₀) (searched self-X #f metric 7 kws))
      (check-rows metric (exact-terms metric self-X self-X) D₀ I₀ 7 #:self #t #:name "self"))))

(test-gpu "every ivfflat distance is within the value bound of its pair's, at the default nprobe"
  (for* ([c (in-list (cases))]
         [metric (in-list ivf-metrics)])
    (define-values (X Q) (case-rows c metric))
    (define terms (exact-terms metric X Q))
    (law-case (format "~a ~a" metric (ncase-name c))
      (define-values (D I) (searched X Q metric 7 '((#:algorithm . ivfflat))))
      (define over
        (for*/list ([(D-row I-row terms-row) (in-parallel D I terms)]
                    [(d j) (in-parallel D-row I-row)]
                    [r (in-value (match (vector-ref terms-row j)
                                   [(cons e ε) (ratio-of metric (inexact->exact d) e ε)]))]
                    #:unless (<= r 1))
          (list j r)))
      (check-equal? over '()))))

(define (sorted? row descending)
  (for/and ([a (in-list row)]
            [b (in-list (cdr row))])
    (if descending
        (>= a b)
        (<= a b))))

(define (structure-violations I n self)
  (for/list ([I-row (in-list I)]
             [i (in-naturals)]
             #:unless (and (for/and ([j (in-list I-row)])
                             (and (<= 0 j) (< j n) (not (and self (= i j)))))
                           (not (check-duplicates I-row))))
    i))

(test-gpu "IVF rows are in range, distinct, sorted and without self, at k past 256"
  (define X (seeded 41 (lambda () (uniform-rows 2000 16))))
  (define Q (seeded 42 (lambda () (uniform-rows 50 16))))
  (for* ([algorithm (in-list '(ivfflat ivfpq))]
         [metric (in-list '(euclidean inner-product))]
         [k (in-list '(10 257 1000))]
         [query (in-list (list Q #f))])
    (law-case (format "~a ~a k ~a ~a" algorithm metric k (if query "query" "self"))
      (define-values (D I)
        (searched X query metric k `((#:algorithm . ,algorithm) (#:nlist . 8) (#:nprobe . 8))))
      (define self (not query))
      (check-true (for/and ([row (in-list D)])
                    (sorted? row (descending? metric))))
      (check-equal? (structure-violations I 2000 self)
                    '()
                    (format "~a ~a k ~a" algorithm metric k)))))
