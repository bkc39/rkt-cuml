#lang racket/base

(require (only-in "private/random-forest-regression-twin-data.rkt" test-option-twins))

(test-option-twins 'float32)
