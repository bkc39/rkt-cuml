#lang racket/base

(require (only-in "private/neighbors-twin-data.rkt" check-cuml-graph-twins graph-twins)
         (only-in "private/python-env.rkt" test-twin))

(test-twin "the graph is Python cuML's: indptr and data bitwise, indices up to ties"
  (check-cuml-graph-twins (for*/list ([query? '(#t #f)]
                                      [t (in-list (graph-twins query?))]
                                      [mode '(connectivity distance)])
                            (cons t mode))))
