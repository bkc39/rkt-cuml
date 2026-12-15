#lang racket/base

(require (only-in racket/port with-output-to-string)
         racket/runtime-path
         (only-in racket/system system*)
         (only-in rackunit check-false check-regexp-match test-case)
         (only-in "../lint/private/modules.rkt" with-temporary-directory write-module))

(define-runtime-path resyntax-script "resyntax.sh")

(define hash-unquote '((define x 1) (list `#hasheq((a . ,x)))))

(test-case "a file Resyntax skips fails the lane, named with its error"
  (with-temporary-directory
   (root "resyntax-skip-~a")
   (define file (build-path root "hash-unquote.rkt"))
   (write-module file "#lang racket/base" hash-unquote)
   (define ok? #f)
   (define output
     (with-output-to-string
      (lambda ()
        (parameterize ([current-error-port (current-output-port)])
          (set!
           ok?
           (system* (find-executable-path "bash") resyntax-script "--file" (path->string file)))))))
   (check-false ok?)
   (check-regexp-match #rx"resyntax: files skipped, not analysed: 1\n" output)
   (check-regexp-match #rx"\n  [^\n]*resyntax-skip-[0-9]+/hash-unquote[.]rkt\n" output)
   (check-regexp-match #rx"\n    [^\n]*visit is missing original path" output)
   (check-false (regexp-match? #rx"no suggestions" output))))
