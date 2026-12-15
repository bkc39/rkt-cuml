#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/hyperparameters define-codes define-hyperparameters)
         (only-in raft current-device-resources))

(provide metric-code
         (struct-out nearest-neighbors-result)
         nearest-neighbors-fit
         nearest-neighbors-fit/who
         nearest-neighbors-kneighbors
         nearest-neighbors-kneighbors/who
         nearest-neighbors-params)

(define-hyperparameters nearest-neighbors-params
  [n-neighbors 5]
  [algorithm 'auto]
  [metric 'euclidean]
  [p 2])

(define-codes metric-code
  [sqeuclidean 0]
  [euclidean 1]
  [cosine 2]
  [manhattan 3]
  [inner-product 6]
  [chebyshev 7]
  [canberra 8]
  [minkowski 9]
  [correlation 10]
  [haversine 13]
  [jensenshannon 15])

(struct nearest-neighbors-result
        (X n-samples-fit n-features-in n-neighbors effective-metric effective-p fit-method index))

(define/who (nearest-neighbors-fit who
                                   X
                                   #:hyperparameters nearest-neighbors-params
                                   #:resources [resources (current-device-resources)])
  (error 'unimplemented))

(define/who (nearest-neighbors-kneighbors who
                                          result
                                          [X #f]
                                          #:n-neighbors [n-neighbors #f]
                                          #:resources [resources (current-device-resources)])
  (error 'unimplemented))
