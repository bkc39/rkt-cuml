#lang racket/base

(require (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-result-fit-method)
         (only-in racket/function curry)
         (only-in racket/list check-duplicates count split-at take)
         (only-in racket/match match-define)
         (only-in racket/math infinite?)
         (only-in racket/sequence in-slice sequence->list)
         (only-in rackunit check-equal? check-not-false check-regexp-match check-true test-case)
         (only-in raft device-matrix->list*)
         (only-in "private/neighbors-calls.rkt" on)
         (only-in "private/neighbors-data.rkt" ivfpq-launch-steps kind-rows seeded uniform-rows)
         (only-in "private/neighbors-twin-data.rkt" answers check-cuml-twins request twin)
         (only-in "private/python-env.rkt" bits->floats test-twin))

(define (rbc-twins)
  (for*/list ([data (in-list (list '(uniform 2 euclidean)
                                   '(uniform 3 euclidean)
                                   '(clustered 2 euclidean)
                                   '(clustered 3 euclidean)
                                   '(haversine 2 haversine)))]
              [k (in-list '(7 25))]
              [query? (in-list '(#t #f))])
    (match-define (list kind d metric) data)
    (define-values (X Q) (split-at (seeded (+ 90 d) (lambda () (kind-rows kind 440 d))) 400))
    (twin (format "rbc ~a ~ad k ~a ~a" kind d k (if query? "query" "self"))
          X
          (and query? Q)
          metric
          2
          k
          'float32)))

(test-twin "rbc searches are Python cuML's rbc: distances bitwise, indices up to ties"
  (check-cuml-twins (rbc-twins) #:op "cuml-rbc" #:algorithm 'rbc))

(define auto-configs
  (list '(euclidean 2 uniform (1 2 3 4))
        '(minkowski 2 uniform (1 2 3 4))
        '(minkowski 3 uniform (1 2 3 4))
        '(haversine 2 haversine (2))
        '(sqeuclidean 2 uniform (1 2 3 4))))

(define (auto-twins)
  (for*/list ([config (in-list auto-configs)]
              #:do [(match-define (list metric p kind ds) config)]
              [d (in-list ds)]
              [shape (in-list '((100 10) (100 11) (99 10) (121 11) (120 11)))])
    (match-define (list n k) shape)
    (define X (seeded (+ n d) (lambda () (kind-rows kind n d))))
    (twin (format "auto ~ad ~a p ~a n ~a k ~a" d metric p n k) X #f metric p k 'float32)))

(test-twin "'auto picks Python cuML's _fit_method"
  (define twins (auto-twins))
  (define asked (map (curry request "fit-method") twins))
  (for ([t (in-list twins)]
        [theirs (in-list (answers asked))])
    (match-define (twin name X _ metric p k _) t)
    (test-case name
      (define r
        (nearest-neighbors-fit (on X 'float32)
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
  (/ (for/sum ([row (in-list I)] [row* (in-list I*)]) (count (lambda (j) (member j row*)) row))
     (exact->inexact (* (length I) (length (car I))))))

(test-twin "Python cuML's raw IVF still pads, leaves k > 256 unsorted and breaks correlation"
  (define small (seeded 95 (lambda () (uniform-rows 64 4))))
  (define wide (seeded 96 (lambda () (uniform-rows 2000 16))))
  (define corr (seeded 97 (lambda () (uniform-rows 3000 16))))
  (match-define (list padded unsorted correlated)
    (answers (list (raw (twin "padding" small (take small 4) 'euclidean 2 10 'float32)
                        'ivfflat
                        (hasheq 'nlist 64 'nprobe 1))
                   (raw (twin "k 300" wide (take wide 20) 'euclidean 2 300 'float32)
                        'ivfflat
                        (hasheq 'nlist 8 'nprobe 8))
                   (raw (twin "correlation" corr (take corr 100) 'correlation 2 10 'float32)
                        'ivfflat
                        (hasheq 'nlist 8 'nprobe 8)))))
  (match-define (cons padded-row _) (distance-rows padded 10))
  (match-define (cons padded-indices _) (hash-ref padded 'indices))
  (check-true (ormap infinite? padded-row) "U-N11: a padded row holds an infinite distance")
  (check-not-false (check-duplicates padded-indices) "U-N11: a padded row repeats an index")
  (check-true (ormap unsorted? (distance-rows unsorted 300)) "U-N12: a row past k 256 is unsorted")
  (define r
    (nearest-neighbors-fit (on corr 'float32)
                           #:algorithm 'brute
                           #:metric 'correlation
                           #:n-neighbors 10))
  (define-values (_D I)
    (nearest-neighbors-kneighbors r (on (take corr 100) 'float32)))
  (define recall (recall-against (hash-ref correlated 'indices) (device-matrix->list* I)))
  (check-true (< recall 0.9) (format "U-N14: full-probe correlation recall ~a" recall))
  (check-true (positive? (hash-ref correlated 'x_changed)) "U-N14: the caller's X is changed"))

(define (launch-twins)
  (for/list ([step (in-list ivfpq-launch-steps)]
             [seed (in-naturals 100)])
    (match-define (list metric n d nlist) step)
    (define X (seeded seed (lambda () (uniform-rows n d))))
    (raw (twin (format "ivfpq ~a n ~a d ~a nlist ~a" metric n d nlist) X (take X 1) metric 2 1 'float32)
         'ivfpq
         (hasheq 'nlist nlist 'nprobe nlist 'M 0 'n_bits 8))))

(test-twin "Python cuML's raw ivfpq fails to launch the fifth of five small searches (U-N23)"
  (define-values (launched failed) (split-at (answers (launch-twins)) 4))
  (check-equal? (map (lambda (theirs) (hash-ref theirs 'error #f)) launched) '(#f #f #f #f))
  (check-regexp-match #rx"AlgorithmLauncher\\.cpp line=47: .*cudaErrorInvalidValue"
                      (hash-ref (car failed) 'error "")))
