#lang racket/base

(require (only-in "private/random-forest-regression-twin-data.rkt" test-weighted-twins))

(test-weighted-twins 'float32)
