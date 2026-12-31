#lang racket/base

(require (only-in "private/random-forest-oob-twins.rkt" test-regressor-oob-twins))

(test-regressor-oob-twins 'float32)
