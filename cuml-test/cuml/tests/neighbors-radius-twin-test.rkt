#lang racket/base

(require (only-in cuml/neighbors nearest-neighbors-fit nearest-neighbors-radius-neighbors-graph)
         (only-in racket/list split-at take)
         (only-in racket/match match-define)
         (only-in rackunit check-true)
         (only-in raft list*->device-matrix)
         (only-in threading ~>)
         (only-in "private/common-data.rkt" seeded)
         (only-in "private/cuml-error.rkt" check-cuml-error prefixed)
         (only-in "private/neighbors-data.rkt" kind-rows offset-clustered-rows uniform-rows)
         (only-in "private/neighbors-radius-oracle.rkt"
                  check-radius-referee
                  radius-rows
                  radius-searched
                  subset?)
         (only-in "private/neighbors-twin-data.rkt"
                  answers
                  check-cuml-radius-twins
                  radius-request
                  radius-twin)
         (only-in "private/python-env.rkt" test-twin))

(define configs '((uniform 0.1) (grid 1) (grid 1.4142135623730951) (dyadic 0.5)))

(define (twins)
  (for*/list ([d (in-list '(2 3))]
              [config (in-list configs)]
              [algorithm (in-list '(rbc brute))]
              [query? (in-list '(#t #f))])
    (match-define (list kind radius) config)
    (define-values (X Q) (seeded (+ 60 d) (lambda () (split-at (kind-rows kind 1100 d) 1000))))
    (radius-twin (format "~a d ~a r ~a ~a ~a" kind d radius algorithm (if query? "query" "self"))
                 X
                 (and query? Q)
                 radius
                 algorithm)))

(test-twin "Python cuML's radius graph rows are ours, on well-scaled data"
  (check-cuml-radius-twins (twins)))

(define (answer kind t)
  (~> (radius-request kind t) list answers car))

(define (offset-case)
  (define X (offset-clustered-rows 4000 2 1000 1))
  (values X (take X 200)))

(define (spread-rows)
  (seeded 61 (lambda () (uniform-rows 400 2))))

(test-twin "upstream record U-N24: Python cuML misses pairs far from the origin"
  (define-values (X Q) (offset-case))
  (define their-rows
    (~> (answer "cuml-radius-graph" (radius-twin "offset" X Q 1e-2 'rbc)) (hash-ref 'rows)))
  (define mine (radius-rows (radius-searched X Q 1e-2 'connectivity)))
  (define missed
    (for/sum ([a (in-list their-rows)] [b (in-list mine)])
             (check-true (subset? a b))
             (- (length b) (length a))))
  (check-true (positive? missed) "Python cuML misses pairs here (U-N24)"))

(test-twin "where Python cuML misses pairs far from the origin, ours is the referee's"
  (define-values (X Q) (offset-case))
  (check-radius-referee "offset" (radius-searched X Q 1e-2 'distance) X Q 1e-2 'distance))

(test-twin "upstream record U-N25: Python cuML reads padding at a huge radius, ours refuses it"
  (define U (spread-rows))
  (define raw (answer "rbc-radius-raw" (radius-twin "huge" U U 3.0373e9 'rbc)))
  (check-true (> (apply max (hash-ref raw 'degrees)) 400) "padding read as neighbours (U-N25)")
  (check-cuml-error 'logic
                    (prefixed "nearest-neighbors-radius-neighbors-graph: "
                              #rx"^radius: 3037300000 plus the ball cover's rounding allowance ")
                    (lambda ()
                      (nearest-neighbors-radius-neighbors-graph
                       (nearest-neighbors-fit (list*->device-matrix U #:dtype 'float32))
                       #:radius 3.0373e9))))
