#lang racket/base

(require (only-in "private/random-forest-oob-laws.rkt" test-oob-answers))

(test-oob-answers 'float32)
