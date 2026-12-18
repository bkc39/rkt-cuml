#lang racket/base

(require (only-in "private/neighbors-digits.rkt" digits queries)
         (only-in "private/neighbors-twin-data.rkt" check-cuml-twins twin)
         (only-in "private/python-env.rkt" test-twin))

(test-twin "digits against Python cuML, (queries) and self mode"
  (check-cuml-twins
   (append (for*/list ([metric (in-list '(euclidean sqeuclidean
                                                    manhattan
                                                    chebyshev
                                                    cosine
                                                    correlation
                                                    canberra
                                                    inner-product))]
                       [k (in-list '(1 5 10))])
             (twin (format "digits ~a k ~a" metric k) (digits) (queries) metric 2 k 'float64))
           (for*/list ([metric (in-list '(euclidean manhattan cosine))]
                       [k (in-list '(1 5 10))])
             (twin (format "digits self ~a k ~a" metric k) (digits) #f metric 2 k 'float64)))))
