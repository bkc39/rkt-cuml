#lang racket/base

(require (only-in "private/random-forest-regression-laws.rkt" test-forest-schedules))

(test-forest-schedules 'float64)
