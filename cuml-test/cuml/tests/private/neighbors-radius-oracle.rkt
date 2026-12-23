#lang racket/base

(require (only-in cuml/neighbors nearest-neighbors-fit nearest-neighbors-radius-neighbors-graph)
         (only-in racket/flonum fl* fl+ fl- fl<= flsingle flsqrt flvector-ref for*/flvector)
         (only-in racket/list append*)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? test-case)
         (only-in raft list*->device-matrix shape)
         (only-in "neighbors-graph-data.rkt" graph-parts)
         (only-in "neighbors-oracle.rkt" γ η))

(provide check-radius-referee
         entries
         exact-squared
         graph-lists
         radius-band
         radius-referee
         radius-rows
         radius-searched
         subset?)

(define (exact-squared q x)
  (for/sum ([a (in-list q)] [b (in-list x)]) (expt (- (inexact->exact a) (inexact->exact b)) 2)))

(define (flat rows)
  (for*/flvector ([row (in-list rows)] [v (in-list row)]) (flsingle (real->double-flonum v))))

(define (squared-sum qs i xs j d)
  (for/fold ([s 0.0]) ([c (in-range d)])
    (define diff (flsingle (fl- (flvector-ref qs (+ (* i d) c)) (flvector-ref xs (+ (* j d) c)))))
    (flsingle (fl+ s (flsingle (fl* diff diff))))))

(define (radius-referee X Q radius mode)
  (define d (length (car X)))
  (define n (length X))
  (define xs (flat X))
  (define qs (flat (or Q X)))
  (define r32 (flsingle (real->double-flonum radius)))
  (define e2 (flsingle (fl* r32 r32)))
  (define rows
    (for/list ([i (in-range (length (or Q X)))])
      (for*/list ([j (in-range n)]
                  #:unless (and (not Q) (= i j))
                  [s (in-value (squared-sum qs i xs j d))]
                  #:when (fl<= s e2))
        (cons j
              (if (eq? mode 'distance)
                  (flsingle (flsqrt s))
                  1.0)))))
  (define entries (append* rows))
  (values (for/fold ([at '(0)]
                     #:result (reverse at))
                    ([row (in-list rows)])
            (cons (+ (car at) (length row)) at))
          (map car entries)
          (map cdr entries)))

(define (subset? small large)
  (for/and ([j (in-list small)])
    (and (memv j large) #t)))

(define (graph-lists G)
  (define-values (indptr indices data) (graph-parts G))
  (list indptr indices data))

(define (entries G)
  (match-define (list indptr indices data) (graph-lists G))
  (define cols (list->vector indices))
  (define vals (list->vector data))
  (for/list ([a (in-list indptr)]
             [b (in-list (cdr indptr))])
    (for/hash ([e (in-range a b)])
      (values (vector-ref cols e) (vector-ref vals e)))))

(define (radius-band radius d)
  (define r² (expt (inexact->exact radius) 2))
  (define g (γ (+ d 4)))
  (define slack (* (+ d 2) η))
  (values (- (* r² (- 1 g)) slack) (+ (* r² (+ 1 g)) slack)))

(define (radius-rows G)
  (match-define (list indptr indices _) (graph-lists G))
  (define at (list->vector indices))
  (for/list ([a (in-list indptr)]
             [b (in-list (cdr indptr))])
    (for/list ([e (in-range a b)])
      (vector-ref at e))))

(define (check-radius-referee name G X Q radius mode)
  (test-case name
    (define-values (indptr indices data) (radius-referee X Q radius mode))
    (check-equal? (shape G)
                  (list (if Q
                            (length Q)
                            (length X))
                        (length X)))
    (check-equal? (graph-lists G) (list indptr indices data))))

(define (radius-searched X
                         Q
                         radius
                         mode
                         #:algorithm [algorithm 'auto]
                         #:n-neighbors [k 5]
                         #:dtype [dt 'float32])
  (define r
    (nearest-neighbors-fit (list*->device-matrix X #:dtype dt)
                           #:algorithm algorithm
                           #:n-neighbors k))
  (nearest-neighbors-radius-neighbors-graph r
                                            (and Q (list*->device-matrix Q #:dtype dt))
                                            #:radius radius
                                            #:mode mode))
