#lang info

#|review: ignore|#

(define collection 'multi)
(define version "0.1")
(define deps '("base" ("raft" #:version "0.3") "cuml-core-lib"))
(define pkg-desc "cuML nearest-neighbors bindings (no documentation)")
(define pkg-authors '(bkc))
(define license 'Apache-2.0)
