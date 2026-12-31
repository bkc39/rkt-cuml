#lang racket/base

(require (only-in cuml/core/private/native cuml-family-libcuml-version load-family)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path)

(provide libcuml-version)

(define-runtime-path native-libs-dir "../native-libs")

(define ensemble (load-family "ensemble" native-libs-dir))
(define libcuml-version (cuml-family-libcuml-version ensemble))
