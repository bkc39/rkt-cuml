#lang racket/base

(require (only-in racket/list split-at take)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-data.rkt" offset-clustered-rows seeded uniform-rows)
         (only-in "private/neighbors-radius-oracle.rkt" check-radius-referee radius-searched))

(define (check-offset d offset radius seed)
  (define X (offset-clustered-rows 4000 d offset seed))
  (define Q (take X 200))
  (check-radius-referee (format "d ~a offset ~a r ~a seed ~a" d offset radius seed)
                        (radius-searched X Q radius 'distance)
                        X
                        Q
                        radius
                        'distance))

(test-gpu "clusters far from the origin lose no pair: the graph equals the float32 referee"
  (for* ([d (in-list '(1 2 3))]
         [offset (in-list '(0 100 1000))]
         [radius (in-list '(1e-3 1e-2))]
         [seed (in-list '(1 2))])
    (check-offset d offset radius seed)))

(test-gpu "the self graph of clusters far from the origin equals the float32 referee"
  (define X (offset-clustered-rows 2000 2 1000 1))
  (for ([radius (in-list '(1e-3 1e-2))])
    (check-radius-referee (format "self offset 1000 r ~a" radius)
                          (radius-searched X #f radius 'connectivity)
                          X
                          #f
                          radius
                          'connectivity)))

(test-gpu "one far query row widens no other row's search and is not refused"
  (define-values (X Q) (seeded 71 (lambda () (split-at (uniform-rows 1199 2) 1000))))
  (for ([far (in-list '(1.4e12 1e6))])
    (define with-far (append Q (list (list far 0.0))))
    (check-radius-referee (format "far row at ~a" far)
                          (radius-searched X with-far 0.01 'distance)
                          X
                          with-far
                          0.01
                          'distance)))
