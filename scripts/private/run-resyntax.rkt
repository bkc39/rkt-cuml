#lang racket/base

(require (for-syntax racket/base
                     syntax/parse/pre)
         racket/runtime-path
         (only-in racket/system system*)
         (only-in rackunit define-check fail-check)
         (only-in syntax/parse/define define-syntax-parse-rule))

(provide check-no-match
         run-resyntax
         with-environment)

(define-runtime-path resyntax-script "../resyntax.sh")

(define-syntax-parse-rule (with-environment ([name:expr value:expr] ...) body:expr ...+)
  (parameterize ([current-environment-variables
                  (environment-variables-copy (current-environment-variables))])
    (putenv name value) ...
    body ...))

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

(define-check (check-no-match pattern output)
  (when (regexp-match? pattern output)
    (fail-check (format "~s matched the output:\n~a" pattern output))))
