#lang racket/base

(require (only-in "private/random-forest-regression-twin-data.rkt" test-real-twins))

(test-real-twins 'float32)
