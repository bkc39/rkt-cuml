#lang racket/base

(require (only-in cuml/neighbors nearest-neighbors-params)
         (only-in racket/match match-define)
         (only-in rackunit check-equal?)
         (only-in "private/neighbors-data.rkt" case-rows ncase-name referee-cases)
         (only-in "private/neighbors-twin-data.rkt"
                  check-cuml-twins
                  neighbors-twin-params
                  twin
                  twin-configs)
         (only-in "private/python-env.rkt" test-twin))

(test-twin "the hyperparameters are Python cuML's"
  (define theirs (neighbors-twin-params #:unbound '(radius algo-params metric-params n-jobs)))
  (check-equal? theirs
                (for/hasheq ([(key value) (in-hash (nearest-neighbors-params))]
                             #:unless (memq key '(nlist nprobe M n-bits)))
                  (values key value))))

(test-twin "query searches are Python cuML's: distances bitwise, indices up to ties"
  (check-cuml-twins (for*/list ([c (in-list (referee-cases))]
                                [config (in-list (twin-configs))]
                                [dt (in-list (if (equal? (ncase-name c) "uniform 400x3/40 seed 1")
                                                 '(float32 float64)
                                                 '(float32)))])
                      (match-define (cons metric p) config)
                      (define-values (X Q) (case-rows c metric))
                      (twin (format "~a p ~a ~a ~a" metric p (ncase-name c) dt) X Q metric p 7 dt))))
