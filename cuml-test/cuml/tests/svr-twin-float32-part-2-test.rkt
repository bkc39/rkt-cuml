#lang racket/base

(require (only-in "private/python-env.rkt" test-twin)
         (only-in "private/svr-twin-data.rkt" check-svr-twins))

(test-twin "float32 linear, rbf and sigmoid svr fits are Python cuML's, bit for bit"
  (check-svr-twins 'float32 '(linear rbf sigmoid)))
