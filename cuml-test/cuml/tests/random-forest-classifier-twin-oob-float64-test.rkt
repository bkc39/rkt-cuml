#lang racket/base

(require (only-in "private/random-forest-oob-twins.rkt" test-classifier-oob-twins))

(test-classifier-oob-twins 'float64)
