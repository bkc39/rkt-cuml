#lang racket/base

(require (only-in "private/neighbors-twin-data.rkt"
                  check-sklearn-twins
                  graph-search
                  graph-twins
                  sklearn-metrics
                  twin-metric
                  twin-p)
         (only-in "private/python-env.rkt" test-twin))

(define (refereed? t)
  (and (memq (twin-metric t) sklearn-metrics)
       (eqv? (twin-p t) (if (eq? (twin-metric t) 'minkowski) 3 2))))

(test-twin "sklearn's float64 graph referees ours within ε"
  (check-sklearn-twins (for*/list ([query? '(#t #f)]
                                   [t (in-list (graph-twins query?))]
                                   #:when (refereed? t))
                         t)
                       #:op "sklearn-graph"
                       #:search graph-search))
