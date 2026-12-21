#lang racket/base

(require (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-result-fit-method)
         (only-in racket/list check-duplicates take)
         (only-in racket/match match-define)
         (only-in racket/math infinite?)
         (only-in racket/sequence in-slice sequence->list)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft device-matrix->list* list*->device-matrix)
         (only-in "private/neighbors-data.rkt"
                  clustered-rows
                  haversine-rows
                  seeded
                  uniform-rows)
         (only-in "private/neighbors-twin-data.rkt" answers check-cuml-twins request twin)
         (only-in "private/python-env.rkt" bits->floats test-twin))

(define (split all n)
  (values (take all n) (list-tail all n)))

(define (rbc-twins)
  (for*/list ([data (in-list `((uniform 2 ,uniform-rows) (uniform 3 ,uniform-rows)
                                                         (clustered 2 ,clustered-rows)
                                                         (clustered 3 ,clustered-rows)
                                                         (haversine 2 #f)))]
              [k (in-list '(7 25))]
              [query? (in-list '(#t #f))])
    (define-values (name d make) (apply values data))
    (define all
      (seeded (+ 90 d)
              (lambda ()
                (if make
                    (make 440 d)
                    (haversine-rows 440)))))
    (define-values (X Q) (split all 400))
    (define metric
      (if make
          'euclidean
          'haversine))
    (twin (format "rbc ~a ~ad k ~a ~a" name d k (if query? "query" "self"))
          X
          (and query? Q)
          metric
          2
          k
          'float32)))

(test-twin "rbc searches are Python cuML's rbc: distances bitwise, indices up to ties"
  (check-cuml-twins (rbc-twins) #:op "cuml-rbc" #:algorithm 'rbc))

(define (auto-twins)
  (for*/list ([d (in-list '(1 2 3 4))]
              [config (in-list '((euclidean 2) (minkowski 2) (minkowski 3) (haversine 2)
                                                (sqeuclidean 2)))]
              #:unless (and (eq? (car config) 'haversine) (not (= d 2)))
              [shape (in-list '((100 10) (100 11) (99 10) (121 11) (120 11)))])
    (define-values (metric p) (apply values config))
    (define-values (n k) (apply values shape))
    (define X
      (seeded (+ n d)
              (lambda ()
                (if (eq? metric 'haversine)
                    (haversine-rows n)
                    (uniform-rows n d)))))
    (twin (format "auto ~ad ~a p ~a n ~a k ~a" d metric p n k) X #f metric p k 'float32)))

(test-twin "'auto picks Python cuML's _fit_method"
  (define twins (auto-twins))
  (for ([t (in-list twins)]
        [theirs (in-list (answers (map (lambda (t) (request "fit-method" t)) twins)))])
    (match-define (twin name X _ metric p k _) t)
    (test-case name
      (define r
        (nearest-neighbors-fit (list*->device-matrix X #:dtype 'float32)
                               #:metric metric
                               #:p p
                               #:n-neighbors k))
      (check-equal? (symbol->string (nearest-neighbors-result-fit-method r))
                    (hash-ref theirs 'fit_method)))))

(define (raw t algorithm params)
  (hash-set* (request "ivf-raw" t) 'algorithm (symbol->string algorithm) 'params params))

(define (distance-rows theirs k)
  (sequence->list (in-slice k (bits->floats 'float32 (hash-ref theirs 'distances_bits)))))

(define (unsorted? row)
  (for/or ([a (in-list row)]
           [b (in-list (cdr row))])
    (> a b)))

(define (recall-against I I*)
  (/ (for/sum ([row (in-list I)] [row* (in-list I*)])
       (for/sum ([j (in-list row)]) (if (member j row*) 1 0)))
     (exact->inexact (* (length I) (length (car I))))))

(test-twin "Python cuML's raw IVF still pads, leaves k > 256 unsorted and breaks correlation"
  (define small (seeded 95 (lambda () (uniform-rows 64 4))))
  (define wide (seeded 96 (lambda () (uniform-rows 2000 16))))
  (define corr (seeded 97 (lambda () (uniform-rows 3000 16))))
  (match-define (list padded unsorted correlated)
    (answers
     (list (raw (twin "padding" small (take small 4) 'euclidean 2 10 'float32)
                'ivfflat
                (hasheq 'nlist 64 'nprobe 1))
           (raw (twin "k 300" wide (take wide 20) 'euclidean 2 300 'float32)
                'ivfflat
                (hasheq 'nlist 8 'nprobe 8))
           (raw (twin "correlation" corr (take corr 100) 'correlation 2 10 'float32)
                'ivfflat
                (hasheq 'nlist 8 'nprobe 8)))))
  (define padded-row (car (distance-rows padded 10)))
  (check-true (ormap infinite? padded-row) "U-N11: a padded row holds an infinite distance")
  (check-true (and (check-duplicates (car (hash-ref padded 'indices))) #t)
              "U-N11: a padded row repeats an index")
  (check-true (ormap unsorted? (distance-rows unsorted 300)) "U-N12: a row past k 256 is unsorted")
  (define r (nearest-neighbors-fit (list*->device-matrix corr #:dtype 'float32)
                                   #:algorithm 'brute
                                   #:metric 'correlation
                                   #:n-neighbors 10))
  (define-values (_D I) (nearest-neighbors-kneighbors r (list*->device-matrix (take corr 100) #:dtype 'float32)))
  (define recall (recall-against (hash-ref correlated 'indices) (device-matrix->list* I)))
  (check-true (< recall 0.9) (format "U-N14: full-probe correlation recall ~a" recall))
  (check-true (positive? (hash-ref correlated 'x_changed)) "U-N14: the caller's X is changed"))
