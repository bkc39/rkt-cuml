#lang racket/base

(require (only-in "private/random-forest-regression-laws.rkt" test-forest-gains))

(test-forest-gains 'float32)
