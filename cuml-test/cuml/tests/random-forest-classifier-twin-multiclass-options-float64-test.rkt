#lang racket/base

(require (only-in "private/random-forest-twin-data.rkt" test-option-twins))

(test-option-twins 'float64 '(k3 k10))
