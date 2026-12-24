#lang racket/base

(require (only-in racket/list append* check-duplicates last)
         (only-in racket/match match match-define)
         (only-in racket/math pi sqr)
         (only-in racket/set list->set set=?)
         (only-in rackunit check-equal?)
         (only-in raft device-matrix->list* dtype shape)
         (only-in "common-data.rkt" gamma unit-roundoff)
         (only-in "linear-data.rkt" law-case)
         (only-in "neighbors-data.rkt" case-rows ncase-n ncase-name referee-cases referee-ks search))

(provide check-referee
         check-rows
         descending?
         distance-violations
         exact-row
         exact-terms
         expanded-l2-bound
         metric-p
         ratio-of
         sorted-columns
         tie-equal?
         u
         γ
         η)

(define u (inexact->exact (unit-roundoff 'float32)))
(define η (expt 2 -149))
(define fine-scale (expt 2 149))

(define current-scale (make-parameter fine-scale))
(define slack (expt 2 -45))

(define γs (make-hasheqv))

(define (γ k)
  (hash-ref! γs k (lambda () (gamma k u))))

(define (up v)
  (* (inexact->exact v) (+ 1 (expt 2 -50))))

(define (scaled row)
  (define scale (current-scale))
  (for/vector ([v (in-list row)])
    (* (inexact->exact v) scale)))

(define (integral? rows)
  (for*/and ([row (in-list rows)]
             [v (in-list row)])
    (and (integer? v) (< (abs v) 1e6))))

(define (descending? metric)
  (eq? metric 'inner-product))

(define (metric-p metric)
  (if (eq? metric 'minkowski) 3 2))

(define squares (make-weak-hasheq))

(define (squared a)
  (hash-ref! squares a (lambda () (for/sum ([v (in-vector a)]) (* v v)))))

(define (dot a b)
  (for/sum ([x (in-vector a)] [y (in-vector b)]) (* x y)))

(define (centred a)
  (define mean (/ (for/sum ([v (in-vector a)]) v) (vector-length a)))
  (for/vector ([v (in-vector a)])
    (- v mean)))

(define (fl v)
  (exact->inexact v))

(define (plogp a m)
  (if (zero? a)
      0.0
      (* a (log (/ a m)))))

(define (row-terms metric p a b)
  (define scale (current-scale))
  (define d (vector-length a))
  (define s2 (/ 1 (* scale scale)))
  (case metric
    [(sqeuclidean euclidean)
     (define s (* s2 (for/sum ([x (in-vector a)] [y (in-vector b)]) (expt (- x y) 2))))
     (define norms (+ (sqrt (fl (* s2 (squared a)))) (sqrt (fl (* s2 (squared b))))))
     (values s
             (up (* (+ (* (fl (γ (+ d 3))) norms norms) (* (+ d 2) (fl η))) (+ 1.0 (expt 2.0 -48)))))]
    [(manhattan)
     (define s (/ (for/sum ([x (in-vector a)] [y (in-vector b)]) (abs (- x y))) scale))
     (values s (* (γ (+ d 1)) s))]
    [(chebyshev)
     (define s
       (/ (for/fold ([m 0])
                    ([x (in-vector a)]
                     [y (in-vector b)])
            (max m (abs (- x y))))
          scale))
     (values s (* u s))]
    [(minkowski)
     (define e
       (expt (for/sum ([x (in-vector a)] [y (in-vector b)]) (expt (fl (/ (abs (- x y)) scale)) p))
             (/ 1.0 p)))
     (values (inexact->exact e)
             (+ (* (+ (γ (+ d 4)) slack) (up e)) (up (expt (fl (* d η)) (/ 1.0 p)))))]
    [(canberra)
     (define s
       (for/sum ([x (in-vector a)] [y (in-vector b)])
                (define denominator (+ (abs x) (abs y)))
                (if (zero? denominator)
                    0
                    (/ (abs (- x y)) denominator))))
     (values s (* (γ (+ d 3)) s))]
    [(cosine)
     (define e (- 1.0 (/ (fl (dot a b)) (sqrt (* (fl (squared a)) (fl (squared b)))))))
     (values (inexact->exact e) (+ (γ (+ d 4)) slack))]
    [(correlation)
     (define ca (centred a))
     (define cb (centred b))
     (define caa (fl (squared ca)))
     (define cbb (fl (squared cb)))
     (define e (- 1.0 (/ (fl (dot ca cb)) (sqrt (* caa cbb)))))
     (define ρa (sqrt (/ (fl (squared a)) caa)))
     (define ρb (sqrt (/ (fl (squared b)) cbb)))
     (values (inexact->exact e)
             (+ (* (γ (+ (* 2 d) 6)) (up (+ (* ρa ρb) (* ρa ρa) (* ρb ρb)))) slack))]
    [(inner-product)
     (values (- (* s2 (dot a b)))
             (+ (* (γ d) s2 (for/sum ([x (in-vector a)] [y (in-vector b)]) (abs (* x y)))) (* d η)))]
    [(haversine)
     (match-define (vector lat1 lon1) (vector-map-fl a))
     (match-define (vector lat2 lon2) (vector-map-fl b))
     (define h
       (+ (expt (sin (/ (- lat1 lat2) 2)) 2)
          (* (cos lat1) (cos lat2) (expt (sin (/ (- lon1 lon2) 2)) 2))))
     (define θ (* 2 (asin (sqrt (min 1.0 h)))))
     (values (inexact->exact θ)
             (+ (expt 2 -19)
                slack
                (if (> θ (/ pi 2))
                    (up (antipodal-spread))
                    0)))]
    [(jensenshannon)
     (define-values (J spread mass)
       (for/fold ([J 0.0]
                  [spread 0.0]
                  [mass 0.0])
                 ([x (in-vector (vector-map-fl a))]
                  [y (in-vector (vector-map-fl b))])
         (define m (/ (+ x y) 2))
         (values (+ J (* 0.5 (+ (plogp x m) (plogp y m))))
                 (+ spread (abs (plogp x m)) (abs (plogp y m)))
                 (+ mass x y))))
     (values (inexact->exact (max J 0.0))
             (+ (* (γ (+ d 4)) (up spread)) (* 2 u (up mass)) (* slack (up (+ J spread)))))]))

(define (antipodal-spread)
  (acos (- 1.0 (* 2.0 (fl (γ 16))))))

(define (vector-map-fl a)
  (define scale (current-scale))
  (for/vector ([v (in-vector a)])
    (fl (/ v scale))))

(define (exact-terms metric X Q #:p [p (metric-p metric)])
  (parameterize ([current-scale (if (and (integral? X) (integral? Q)) 1 fine-scale)])
    (define xs (map scaled X))
    (for/vector ([q (in-list Q)])
      (define b (scaled q))
      (for/vector ([a (in-list xs)])
        (define-values (e ε) (row-terms metric p a b))
        (cons e ε)))))

(define (ratio-of metric D e ε)
  (define-values (deviation bound)
    (case metric
      [(euclidean) (values (abs (- (* D D) e)) (+ ε (* 4 u (+ e ε))))]
      [(inner-product) (values (abs (- (- D) e)) ε)]
      [(jensenshannon) (values (abs (- (fl D) (sqrt (fl e)))) (+ (sqrt (fl ε)) (* 2 (fl u) (fl D))))]
      [else (values (abs (- D e)) ε)]))
  (cond
    [(zero? deviation) 0.0]
    [(zero? bound) +inf.0]
    [else (fl (/ (inexact->exact deviation) (inexact->exact bound)))]))

(define (sorted-columns row descending)
  (for/and ([a (in-list row)]
            [b (in-list (cdr row))])
    (if descending
        (>= a b)
        (<= a b))))

(define (check-shape D I m k)
  (check-equal? (list (dtype D) (dtype I)) '(float32 int64))
  (check-equal? (list (shape D) (shape I)) (list (list m k) (list m k))))

(struct candidate (index e ε))

(define (check-rows metric terms Ds Is k #:self [self #f] #:name [name ""])
  (define n (vector-length (vector-ref terms 0)))
  (define violations
    (for/list ([D-row (in-list Ds)]
               [I-row (in-list Is)]
               [terms-row (in-vector terms)]
               [i (in-naturals)])
      (row-violations metric terms-row D-row I-row i k n self name)))
  (check-equal? (append* violations) '()))

(define (row-violations metric terms-row D-row I-row i k n self name)
  (define candidates
    (for/list ([t (in-vector terms-row)]
               [j (in-naturals)]
               #:unless (and self (= i j)))
      (match-define (cons e ε) t)
      (candidate j e ε)))
  (define exact (sort (map candidate-e candidates) <))
  (define ε-most (apply max 0 (map candidate-ε candidates)))
  (define e-k (list-ref exact (sub1 k)))
  (define (fitted? j)
    (and (<= 0 j) (< j n)))
  (define R0
    (and (for/and ([j (in-list I-row)])
           (and (fitted? j) (not (and self (= i j)))))
         (not (check-duplicates I-row))
         (sorted-columns D-row (descending? metric))))
  (define R1
    (for*/list ([(D j) (in-parallel (in-list D-row) (in-list I-row))]
                #:when (fitted? j)
                [r (in-value (match (vector-ref terms-row j)
                               [(cons e ε) (ratio-of metric (inexact->exact D) e ε)]))]
                #:unless (<= r 1))
      (format "~a R1 row ~a index ~a: ~a of the bound" name i j r)))
  (define returned-most
    (for/fold ([m -inf.0])
              ([j (in-list I-row)]
               #:when (fitted? j))
      (max m (car (vector-ref terms-row j)))))
  (define top
    (and (< k (length exact))
         (> (- (list-ref exact k) e-k) (* 2 ε-most))
         (for/list ([c (in-list candidates)]
                    #:when (<= (candidate-e c) e-k))
           (candidate-index c))))
  (append (if R0
              '()
              (list (format "~a R0 row ~a: ~a ~a" name i D-row I-row)))
          R1
          (if (<= returned-most (+ e-k (* 2 ε-most)))
              '()
              (list (format "~a R2 row ~a: ~a past ~a" name i (- returned-most e-k) (* 2 ε-most))))
          (if (or (not top) (set=? (list->set top) (list->set I-row)))
              '()
              (list (format "~a R3 row ~a: ~a against ~a" name i I-row top)))))

(define (check-referee metrics #:cases [cases (referee-cases)])
  (for* ([c (in-list cases)]
         [metric (in-list metrics)])
    (define-values (X Q) (case-rows c metric))
    (define terms (exact-terms metric X Q))
    (law-case (format "~a ~a" metric (ncase-name c))
      (for ([k (in-list (referee-ks (ncase-n c)))])
        (define-values (D I) (search X metric k #:query Q #:p (metric-p metric)))
        (check-shape D I (length Q) k)
        (check-rows metric
                    terms
                    (device-matrix->list* D)
                    (device-matrix->list* I)
                    k
                    #:name (format "k ~a" k))))))

(define (tie-equal? Ds Is Ds* Is*)
  (for/and ([D (in-list Ds)]
            [I (in-list Is)]
            [D* (in-list Ds*)]
            [I* (in-list Is*)])
    (cond
      [(equal? D D*)
       (define last-d (last D))
       (define (below row distances)
         (for/list ([j (in-list row)]
                    [d (in-list distances)]
                    #:unless (= d last-d))
           j))
       (and (set=? (list->set (below I D)) (list->set (below I* D*))) (= (length I) (length I*)))]
      [else #f])))

(define (exact-row row)
  (for/vector ([v (in-list row)])
    (inexact->exact v)))

(define (expanded-l2-bound q x)
  (* 4 (γ (+ (vector-length q) 3)) (+ (squared q) (squared x))))

(define distance-forms
  (hasheq 'direct (lambda (got exact q _x)
                    (define root (sqrt exact))
                    (<= (abs (- got root)) (* (γ (+ (vector-length q) 3)) root)))
          'expanded (lambda (got exact q x) (<= (abs (- (sqr got) exact)) (expanded-l2-bound q x)))))

(define (distance-violations X Q D I #:form form)
  (define within? (hash-ref distance-forms form))
  (define rows
    (for/vector ([row (in-list X)])
      (exact-row row)))
  (for*/list ([(D-row I-row q-row) (in-parallel D I Q)]
              #:do [(define q (exact-row q-row))]
              [(dist j) (in-parallel D-row I-row)]
              #:do [(define x (vector-ref rows j))]
              #:unless
              (within? (inexact->exact dist) (+ (squared q) (squared x) (* -2 (dot q x))) q x))
    (list j dist)))
