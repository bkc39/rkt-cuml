#lang racket/base

(require (only-in "private/random-forest-regression-laws.rkt" test-forest-answers))

(test-forest-answers 'float32)
