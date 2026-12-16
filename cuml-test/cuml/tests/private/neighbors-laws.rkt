#lang racket/base

(require (only-in cuml/neighbors nearest-neighbors-fit nearest-neighbors-result-X)
         (only-in math/flonum flsingle)
         (only-in racket/list append* range shuffle take)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft device-matrix->list* list*->device-matrix)
         (only-in "linear-data.rkt" law-case)
         (only-in "neighbors-data.rkt"
                  all-metrics
                  case-rows
                  clustered-rows
                  dyadic-rows
                  grid-rows
                  haversine-rows
                  integer-rows
                  ncase
                  offset-rows
                  seeded
                  searched
                  simplex-rows
                  uniform-rows
                  usable)
         (only-in "neighbors-oracle.rkt" check-rows exact-terms metric-p ratio-of tie-equal?))

(provide check-digits-integer
         check-digits-self
         check-digits-self-all
         check-float64
         check-integer
         check-permutation
         check-self
         check-symmetry
         check-translation
         rows-for)

(define (rows-for metric n d seed)
  (seeded seed
          (lambda ()
            (case metric
              [(haversine) (haversine-rows n)]
              [(jensenshannon) (simplex-rows n d)]
              [else (uniform-rows n d)]))))

(define (with-duplicates rows count)
  (append rows (take rows count)))

(define self-metrics '(sqeuclidean euclidean manhattan cosine correlation inner-product))

(define (check-self-on name X metric k)
  (define terms (exact-terms metric X X))
  (define-values (D I) (searched X metric k #:p (metric-p metric)))
  (law-case (format "S ~a ~a k ~a" name metric k)
    (for ([row (in-list I)]
          [i (in-naturals)])
      (check-true (not (memv i row)) (format "S1 row ~a keeps itself" i)))
    (check-rows metric terms D I k #:self #t #:name "S2")
    (define-values (D+ I+) (searched X metric (add1 k) #:p (metric-p metric) #:query X))
    (for ([d (in-list D)]
          [d+ (in-list D+)]
          [i+ (in-list I+)]
          [i (in-naturals)])
      (define at (or (index-of i+ i) k))
      (check-equal? (sort d <) (sort (remove-at d+ at) <) (format "S3 row ~a" i)))))

(define (index-of xs x)
  (for/first ([y (in-list xs)]
              [j (in-naturals)]
              #:when (= x y))
    j))

(define (remove-at xs at)
  (append (take xs at) (list-tail xs (add1 at))))

(define (check-self)
  (for ([metric (in-list self-metrics)])
    (define X (seeded 5 (lambda () (uniform-rows 300 8))))
    (check-self-on "uniform 300x8" X metric 7)
    (define G (usable metric (seeded 6 (lambda () (grid-rows 200 4)))))
    (check-self-on "grid 200x4" G metric 5)
    (unless (eq? metric 'correlation)
      (define far (seeded 7 (lambda () (offset-rows 400 16 1000.0))))
      (check-self-on "offset-1000 400x16" far metric 3))
    (define dup (with-duplicates (seeded 8 (lambda () (uniform-rows 150 5))) 50))
    (check-self-on "50 duplicated rows" dup metric 4)
    (unless (eq? metric 'inner-product)
      (law-case (format "S5 ~a" metric)
        (define-values (D I) (searched dup metric 1 #:p (metric-p metric)))
        (for ([i (in-range 150 200)])
          (check-equal? (car (list-ref I i)) (- i 150) (format "row ~a's duplicate" i)))))
    (define small (seeded 9 (lambda () (uniform-rows 40 3))))
    (law-case (format "S4 ~a" metric)
      (define-values (D I) (searched small metric 39 #:p (metric-p metric)))
      (for ([row (in-list I)]
            [i (in-naturals)])
        (check-equal? (sort row <) (remove i (range 40))))))
  (for ([metric (in-list all-metrics)]
        #:unless (memq metric self-metrics))
    (check-self-on "200x8" (rows-for metric 200 8 10) metric 5)))

(define bitwise-metrics '(sqeuclidean manhattan chebyshev inner-product))

(define (check-integer)
  (for* ([d (in-list '(3 16 64))]
         [seed (in-list '(1 2))])
    (define-values (X Q)
      (seeded (+ seed d) (lambda () (values (integer-rows 300 d) (integer-rows 20 d)))))
    (check-integer-rows X Q (format "d ~a seed ~a" d seed) #:dtype 'float32)))

(define (check-digits-integer X Q)
  (check-integer-rows X Q "digits" #:dtype 'float64))

(define (check-digits-self X)
  (define terms (exact-terms 'euclidean X X))
  (for ([k (in-list '(1 5 10))])
    (law-case (format "digits S k ~a" k)
      (define-values (D I) (searched X 'euclidean k #:dtype 'float64))
      (for ([row (in-list I)]
            [i (in-naturals)])
        (check-true (not (memv i row)) (format "S1 row ~a keeps itself" i)))
      (check-rows 'euclidean terms D I k #:self #t #:name "S2"))))

(define (check-digits-self-all X)
  (law-case "digits S4"
    (define head (take X 60))
    (define-values (D I) (searched head 'manhattan 59 #:dtype 'float64))
    (for ([row (in-list I)]
          [i (in-naturals)])
      (check-equal? (sort row <) (remove i (range 60))))))

(define (check-integer-rows X Q name #:dtype dt)
  (for ([metric (in-list (cons 'euclidean bitwise-metrics))])
    (law-case (format "Z ~a ~a" metric name)
      (define terms (exact-terms (if (eq? metric 'euclidean) 'sqeuclidean metric) X Q))
      (define-values (D I) (searched X metric 10 #:query Q #:dtype dt))
      (for ([D-row (in-list D)]
            [I-row (in-list I)]
            [row (in-vector terms)])
        (for ([v (in-list D-row)]
              [j (in-list I-row)])
          (define e (car (vector-ref row j)))
          (case metric
            [(euclidean)
             (define q (inexact->exact v))
             (define ulp (* q (expt 2 -23)))
             (check-true (<= (expt (- q ulp) 2) e (expt (+ q ulp) 2)) (format "√~a as ~a" e v))]
            [(inner-product) (check-equal? (inexact->exact v) (- e))]
            [else (check-equal? (inexact->exact v) e)]))
        (define exact
          (sort (for/list ([t (in-vector row)])
                  (car t))
                <))
        (define returned
          (sort (for/list ([j (in-list I-row)])
                  (car (vector-ref row j)))
                <))
        (check-equal? returned (take exact 10))))))

(define elementwise '(manhattan chebyshev minkowski canberra))

(define (full-matrix X Q metric)
  (define-values (D I) (searched X metric (length X) #:query Q #:p (metric-p metric)))
  (for/list ([D-row (in-list D)]
             [I-row (in-list I)])
    (define slots (make-vector (length X) #f))
    (for ([v (in-list D-row)]
          [j (in-list I-row)])
      (vector-set! slots j v))
    (vector->list slots)))

(define (transposed rows)
  (apply map list rows))

(define (check-symmetry)
  (for* ([d (in-list '(3 16 64))]
         [metric (in-list all-metrics)])
    (define rows (rows-for metric 120 (if (eq? metric 'haversine) 2 d) (+ d 31)))
    (define-values (X Y) (values (take rows 80) (list-tail rows 80)))
    (law-case (format "Y ~a d ~a" metric d)
      (define forward (full-matrix X Y metric))
      (define backward (transposed (full-matrix Y X metric)))
      (cond
        [(memq metric elementwise) (check-equal? forward backward)]
        [else
         (define terms (exact-terms metric X Y))
         (for ([f (in-list forward)]
               [b (in-list backward)]
               [row (in-vector terms)])
           (for ([x (in-list f)]
                 [y (in-list b)]
                 [t (in-vector row)])
             (define bound (* 2 (cdr t)))
             (check-true (<= (abs (- (selection metric x) (selection metric y))) bound)
                         (format "~a and ~a past ~a" x y bound))))]))))

(define (selection metric v)
  (define e (inexact->exact v))
  (case metric
    [(euclidean) (* e e)]
    [(inner-product) (- e)]
    [(jensenshannon) (* e e)]
    [else e]))

(define (shifted rows t)
  (for/list ([row (in-list rows)])
    (map (lambda (v) (+ v t)) row)))

(define (check-translation)
  (for ([d (in-list '(3 16 64))])
    (define rows (seeded (+ 50 d) (lambda () (dyadic-rows 150 d))))
    (define-values (X Q) (values (take rows 120) (list-tail rows 120)))
    (define-values (X+ Q+) (values (shifted X 1024.0) (shifted Q 1024.0)))
    (for ([metric (in-list '(manhattan chebyshev minkowski))])
      (law-case (format "T ~a d ~a" metric d)
        (check-equal? (full-matrix X+ Q+ metric) (full-matrix X Q metric))))
    (law-case (format "T L2 d ~a" d)
      (define terms (exact-terms 'sqeuclidean X+ Q+))
      (define (worst X Q)
        (for*/fold ([m 0])
                   ([(row i) (in-indexed (full-matrix X Q 'sqeuclidean))]
                    [(v j) (in-indexed row)])
          (max m (abs (- (inexact->exact v) (car (vector-ref (vector-ref terms i) j)))))))
      (for ([metric (in-list '(sqeuclidean euclidean))])
        (for* ([(row i) (in-indexed (full-matrix X+ Q+ metric))]
               [(v j) (in-indexed row)])
          (match-define (cons e ε) (vector-ref (vector-ref terms i) j))
          (check-true (<= (ratio-of metric (inexact->exact v) e ε) 1))))
      (when (= d 64)
        (check-true (> (worst X+ Q+) (worst X Q)))))))

(define (in-indexed xs)
  (in-parallel (in-list xs) (in-naturals)))

(define (check-permutation)
  (for* ([d (in-list '(3 16 64))]
         [metric (in-list all-metrics)])
    (define rows (rows-for metric 220 (if (eq? metric 'haversine) 2 d) (+ d 77)))
    (define-values (X Q) (values (take rows 200) (list-tail rows 200)))
    (define π (seeded d (lambda () (shuffle (range 200)))))
    (define X*
      (for/list ([j (in-list π)])
        (list-ref X j)))
    (law-case (format "P ~a d ~a" metric d)
      (for ([k (in-list '(1 10 200))])
        (define-values (D I) (searched X metric k #:query Q #:p (metric-p metric)))
        (define-values (D* I*) (searched X* metric k #:query Q #:p (metric-p metric)))
        (define I**
          (for/list ([row (in-list I*)])
            (map (lambda (j) (list-ref π j)) row)))
        (check-equal? D* D)
        (check-true (tie-equal? D I D* I**))))))

(define (edge-rows)
  (define tie (+ 1.0 (expt 2.0 -24)))
  (list (list tie (- tie) 1e-40 -1e-45)
        (list 0.0 -0.0 (expt 2.0 -149) (expt 2.0 -150))
        (list 0.1 1e18 -3.0000000000000004e18 (+ 1.0 (expt 2.0 -23) (expt 2.0 -24)))
        (list 2.5 -1.5 0.333 7.0)))

(define (check-float64)
  (law-case "N1"
    (define X (edge-rows))
    (define r (nearest-neighbors-fit (list*->device-matrix X #:dtype 'float64) #:metric 'manhattan))
    (define got (device-matrix->list* (nearest-neighbors-result-X r)))
    (for ([g (in-list (append* got))]
          [x (in-list (append* X))])
      (check-true (eqv? g (flsingle x)) (format "~a narrows to ~a" x g))))
  (for ([metric (in-list '(euclidean manhattan cosine correlation))])
    (define-values (X Q)
      (seeded 3 (lambda () (values (offset-rows 300 8 10.0) (offset-rows 20 8 10.0)))))
    (define X64
      (for/list ([row (in-list X)])
        (map (lambda (v) (+ v 1e-9)) row)))
    (define narrowed
      (for/list ([row (in-list X64)])
        (map flsingle row)))
    (law-case (format "N2 ~a" metric)
      (define-values (D I) (searched X64 metric 7 #:query Q #:dtype 'float64))
      (define-values (D32 I32) (searched narrowed metric 7 #:query Q))
      (check-equal? D D32)
      (check-true (tie-equal? D I D32 I32)))
    (law-case (format "N4 ~a" metric)
      (define-values (D I) (searched X64 metric 7 #:query Q #:dtype 'float64))
      (define r
        (nearest-neighbors-fit (list*->device-matrix X64 #:dtype 'float64 #:layout 'col-major)
                               #:metric metric))
      (check-equal? (device-matrix->list* (nearest-neighbors-result-X r))
                    (for/list ([row (in-list X64)])
                      (map flsingle row))))))
