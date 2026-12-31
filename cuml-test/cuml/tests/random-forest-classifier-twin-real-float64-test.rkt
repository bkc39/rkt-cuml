#lang racket/base

(require (only-in "private/random-forest-twin-data.rkt" test-real-twins))

(test-real-twins 'float64)
