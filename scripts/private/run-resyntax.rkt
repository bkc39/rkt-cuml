#lang racket/base

(require racket/runtime-path
         (only-in racket/system system*))

(provide run-resyntax)

(define-runtime-path resyntax-script "../resyntax.sh")

(define (run-resyntax file . options)
  (define output (open-output-string))
  (define ok?
    (parameterize ([current-output-port output]
                   [current-error-port output])
      (apply system*
             (find-executable-path "bash")
             resyntax-script
             (append options (list "--file" (path->string file))))))
  (values ok? (get-output-string output)))
