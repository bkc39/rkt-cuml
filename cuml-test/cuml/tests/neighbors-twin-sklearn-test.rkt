#lang racket/base

(require (only-in "private/neighbors-data.rkt" case-rows ncase-d ncase-name ncase-seed referee-cases)
         (only-in "private/neighbors-twin-data.rkt" check-sklearn-twins sklearn-metrics twin)
         (only-in "private/python-env.rkt" test-twin))

(test-twin "sklearn's float64 distances referee our searches within ε"
  (check-sklearn-twins (for*/list ([c (in-list (referee-cases))]
                                   #:when (and (= (ncase-seed c) 1) (< (ncase-d c) 64))
                                   [metric (in-list sklearn-metrics)])
                         (define-values (X Q) (case-rows c metric))
                         (define p (if (eq? metric 'minkowski) 3 2))
                         (twin (format "~a ~a" metric (ncase-name c)) X Q metric p 7 'float32))))
