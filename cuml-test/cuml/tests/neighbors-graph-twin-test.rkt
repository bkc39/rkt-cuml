#lang racket/base

(require (only-in racket/match match-define)
         (only-in "private/neighbors-data.rkt" case-rows ncase-d ncase-name ncase-seed referee-cases)
         (only-in "private/neighbors-twin-data.rkt"
                  check-cuml-graph-twins
                  check-sklearn-twins
                  sklearn-metrics
                  twin
                  twin-configs
                  twin-metric
                  twin-p)
         (only-in "private/python-env.rkt" test-twin))

(define (graph-cases)
  (for/list ([c (in-list (referee-cases))]
             #:when (and (= (ncase-seed c) 1) (= (ncase-d c) 3)))
    c))

(define (twins query?)
  (for*/list ([c (in-list (graph-cases))]
              [config (in-list (twin-configs))])
    (match-define (cons metric p) config)
    (define-values (X Q) (case-rows c metric))
    (twin (format "~a p ~a ~a ~a" metric p (ncase-name c) (if query? "query" "self"))
          X
          (and query? Q)
          metric
          p
          7
          'float32)))

(test-twin "the graph is Python cuML's: indptr and data bitwise, indices up to ties"
  (check-cuml-graph-twins (for*/list ([query? '(#t #f)]
                                      [t (in-list (twins query?))]
                                      [mode '(connectivity distance)])
                            (cons t mode))))

(test-twin "sklearn's float64 graph referees ours within ε"
  (check-sklearn-twins (for*/list ([query? '(#t #f)]
                                   [t (in-list (twins query?))]
                                   #:when (and (memq (twin-metric t) sklearn-metrics)
                                               (memv (twin-p t) '(2 3))))
                         t)
                       #:graph #t))
