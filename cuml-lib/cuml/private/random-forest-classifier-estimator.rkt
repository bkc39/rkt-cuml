#lang racket/base

(require (only-in cuml/ensemble/private/random-forest-classifier
                  random-forest-classifier-fit/who
                  random-forest-classifier-params
                  random-forest-classifier-predict-log-proba/who
                  random-forest-classifier-predict-proba/who
                  random-forest-classifier-predict/who)
         (only-in "estimator-support.rkt" accuracy-scorer define-predictor))

(provide random-forest-classifier
         random-forest-classifier-model
         random-forest-classifier?)

(define-predictor random-forest-classifier
  #:hyperparameters random-forest-classifier-params
  #:fit random-forest-classifier-fit/who
  #:predict random-forest-classifier-predict/who
  #:scorer accuracy-scorer
  #:predict-proba random-forest-classifier-predict-proba/who
  #:predict-log-proba random-forest-classifier-predict-log-proba/who)
