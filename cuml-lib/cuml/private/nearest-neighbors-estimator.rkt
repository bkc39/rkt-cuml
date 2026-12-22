#lang racket/base

(require (only-in cuml/neighbors/private/nearest-neighbors
                  nearest-neighbors-fit/who
                  nearest-neighbors-kneighbors-graph/who
                  nearest-neighbors-kneighbors/who
                  nearest-neighbors-params
                  nearest-neighbors-radius-neighbors-graph/who)
         (only-in "estimator-support.rkt" define-estimator))

(provide nearest-neighbors
         nearest-neighbors-model
         nearest-neighbors?)

(define-estimator nearest-neighbors
  #:hyperparameters nearest-neighbors-params
  #:fit nearest-neighbors-fit/who
  #:settings (resources)
  #:no-sample-weight
  #:apply values
  [kneighbors nearest-neighbors-kneighbors/who]
  [kneighbors-graph nearest-neighbors-kneighbors-graph/who]
  [radius-neighbors-graph nearest-neighbors-radius-neighbors-graph/who])
