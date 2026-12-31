#lang racket/base

(require (only-in "private/random-forest-laws.rkt" test-forest-laws))

(test-forest-laws 'float64)
