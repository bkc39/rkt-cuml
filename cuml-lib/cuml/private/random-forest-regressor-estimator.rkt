#lang racket/base

(require (only-in cuml/ensemble/private/random-forest-regressor
                  random-forest-regressor-fit/who
                  random-forest-regressor-params
                  random-forest-regressor-predict/who)
         (only-in "estimator-support.rkt" define-predictor))

(provide random-forest-regressor
         random-forest-regressor-model
         random-forest-regressor?)

(define-predictor random-forest-regressor
  #:hyperparameters random-forest-regressor-params
  #:fit random-forest-regressor-fit/who
  #:predict random-forest-regressor-predict/who)
