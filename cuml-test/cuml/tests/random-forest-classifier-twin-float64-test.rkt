#lang racket/base

(require (only-in "private/random-forest-twin-data.rkt" test-python-twins))

(test-python-twins 'float64)
