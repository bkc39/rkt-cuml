#lang racket/base

(require (only-in cuml/neighbors nearest-neighbors-fit nearest-neighbors-kneighbors)
         (only-in racket/list split-at take)
         (only-in racket/match match-define)
         (only-in racket/math exact-floor pi)
         (only-in raft device-matrix->list* list*->device-matrix)
         (only-in "common-data.rkt" float32-rows gaussian))

(provide (struct-out ncase)
         all-metrics
         case-rows
         clustered-rows
         dyadic-rows
         grid-rows
         haversine-rows
         integer-rows
         ivfpq-launch-steps
         kind-rows
         kinds
         listed
         normal-rows
         offset-clustered-rows
         offset-rows
         referee-cases
         referee-ks
         search
         searched
         seeded
         simplex-rows
         uniform-rows
         usable)

(struct ncase (name n m d kind seed) #:transparent)

(define ivfpq-launch-steps
  '((euclidean 512 3 1) (euclidean 512 3 1)
                        (euclidean 512 3 2)
                        (euclidean 512 2 3)
                        (sqeuclidean 512 3 1)))

(define all-metrics
  '(sqeuclidean euclidean
                manhattan
                chebyshev
                minkowski
                canberra
                cosine
                correlation
                inner-product
                haversine
                jensenshannon))

(define kinds '(uniform offset clustered grid))

(define shapes '((400 40 3) (600 30 16) (300 20 64)))

(define (referee-cases)
  (for*/list ([s (in-list shapes)]
              [kind (in-list kinds)]
              [seed (in-list '(1 2))])
    (apply (lambda (n m d) (ncase (format "~a ~ax~a/~a seed ~a" kind n d m seed) n m d kind seed))
           s)))

(define (referee-ks n)
  (list 1 7 n))

(define (seeded seed thunk)
  (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
    (random-seed seed)
    (thunk)))

(define (uniform-rows n d)
  (float32-rows (for/list ([_ (in-range n)])
                  (for/list ([_ (in-range d)])
                    (random)))))

(define (normal-rows n d)
  (float32-rows (for/list ([_ (in-range n)])
                  (for/list ([_ (in-range d)])
                    (gaussian)))))

(define (offset-rows n d [at 100.0])
  (float32-rows (for/list ([_ (in-range n)])
                  (for/list ([_ (in-range d)])
                    (+ at (gaussian))))))

(define (clustered-rows n d)
  (define centres
    (for/list ([_ (in-range 5)])
      (for/list ([_ (in-range d)])
        (random))))
  (float32-rows (for/list ([i (in-range n)])
                  (for/list ([c (in-list (list-ref centres (modulo i 5)))])
                    (+ c (* 1e-3 (gaussian)))))))

(define offset-clusters 8)

(define (offset-clustered-rows n d offset seed)
  (seeded seed
          (lambda ()
            (define centres
              (for/list ([_ (in-range offset-clusters)])
                (for/list ([_ (in-range d)])
                  (gaussian))))
            (float32-rows (for/list ([_ (in-range n)])
                            (for/list ([c (in-list (list-ref centres (random offset-clusters)))])
                              (+ offset c (* 1e-3 (gaussian)))))))))

(define (grid-rows n d)
  (float32-rows (for/list ([_ (in-range n)])
                  (for/list ([_ (in-range d)])
                    (random 4)))))

(define (integer-rows n d)
  (define most (exact-floor (sqrt (/ (expt 2 24) d))))
  (define bound (min 64 (sub1 most)))
  (float32-rows (for/list ([_ (in-range n)])
                  (for/list ([_ (in-range d)])
                    (- (random (add1 (* 2 bound))) bound)))))

(define (dyadic-rows n d)
  (float32-rows (for/list ([_ (in-range n)])
                  (for/list ([_ (in-range d)])
                    (/ (random 32) 8)))))

(define (haversine-rows n)
  (float32-rows (for/list ([_ (in-range n)])
                  (list (* pi (- (random) 0.5)) (* 2 pi (- (random) 0.5))))))

(define (simplex-rows n d)
  (float32-rows (for/list ([_ (in-range n)])
                  (define raw
                    (for/list ([_ (in-range d)])
                      (if (< (random) 0.2)
                          0.0
                          (- (log (- 1.0 (random)))))))
                  (define total (apply + raw))
                  (if (zero? total)
                      (cons 1.0 (cdr raw))
                      (map (lambda (v) (/ v total)) raw)))))

(define (duplicated-rows n d)
  (for*/list ([row (in-list (uniform-rows (quotient n 4) d))]
              [_ (in-range 4)])
    row))

(define (kind-rows kind n d)
  (case kind
    [(uniform) (uniform-rows n d)]
    [(offset) (offset-rows n d)]
    [(clustered) (clustered-rows n d)]
    [(grid) (grid-rows n d)]
    [(normal) (normal-rows n d)]
    [(dyadic) (dyadic-rows n d)]
    [(duplicates) (duplicated-rows n d)]
    [(haversine) (haversine-rows n)]))

(define (case-rows c metric)
  (match-define (ncase _ n m d kind seed) c)
  (seeded (+ (* 1000 seed) (length (memq kind kinds)) (* 7 d))
          (lambda ()
            (define all
              (case metric
                [(haversine) (haversine-rows (+ n m))]
                [(jensenshannon) (simplex-rows (+ n m) d)]
                [(cosine correlation) (take (usable metric (kind-rows kind (* 2 (+ n m)) d)) (+ n m))]
                [else (kind-rows kind (+ n m) d)]))
            (split-at all n))))

(define (usable metric rows)
  (if (memq metric '(cosine correlation))
      (filter (lambda (row) (accepted-under? metric row)) rows)
      rows))

(define (accepted-under? metric row)
  (define exact (map inexact->exact row))
  (define squared (for/sum ([v (in-list exact)]) (* v v)))
  (define mean (/ (apply + exact) (length exact)))
  (define centred (for/sum ([v (in-list exact)]) (expt (- v mean) 2)))
  (if (eq? metric 'cosine)
      (positive? squared)
      (and (positive? centred) (>= centred (* 8 (+ (length row) 2) (expt 2 -24) squared)))))

(define (search X metric k #:p [p 2] #:query [Q #f] #:dtype [dt 'float32])
  (define r
    (nearest-neighbors-fit (list*->device-matrix X #:dtype dt)
                           #:algorithm 'brute
                           #:metric metric
                           #:p p))
  (nearest-neighbors-kneighbors r (and Q (list*->device-matrix Q #:dtype dt)) #:n-neighbors k))

(define (listed D I)
  (list (device-matrix->list* D) (device-matrix->list* I)))

(define (searched X metric k #:p [p 2] #:query [Q #f] #:dtype [dt 'float32])
  (define-values (D I) (search X metric k #:p p #:query Q #:dtype dt))
  (apply values (listed D I)))
