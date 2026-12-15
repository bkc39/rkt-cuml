#lang racket/base

(require racket/runtime-path
         (only-in rackunit check-false check-regexp-match check-true test-case)
         (only-in "../lint/private/modules.rkt" with-temporary-directory write-module)
         (only-in "private/run-resyntax.rkt" run-resyntax))

(define-runtime-path scripts-dir ".")

(define hash-unquote '((define x 1) (list `#hasheq((a . ,x)))))

(define hasheq-call '((define x 1) (list (hasheq 'a x))))

(define info-module '((define collection "fixture")))

(define cuml-module
  '((require (only-in cuml exn:fail:cuml?)
             (only-in raft dtype))
    (list exn:fail:cuml? dtype)))

(define (run-in-actions file)
  (parameterize ([current-environment-variables
                  (environment-variables-copy (current-environment-variables))])
    (putenv "GITHUB_ACTIONS" "true")
    (run-resyntax file)))

(define (check-analysed language forms)
  (with-temporary-directory (root "resyntax-pass-~a")
                            (define file (build-path root "module.rkt"))
                            (write-module file language forms)
                            (define-values (ok? output) (run-in-actions file))
                            (check-true ok? output)
                            (check-false (regexp-match? #rx"files skipped" output) output)
                            (check-false (regexp-match? #rx"::error" output) output)))

(test-case "a file Resyntax skips fails the lane, named with its error"
  (with-temporary-directory
   (root "resyntax-skip-~a")
   (define file (build-path root "hash-unquote.rkt"))
   (write-module file "#lang racket/base" hash-unquote)
   (define-values (ok? output) (run-resyntax file))
   (check-false ok?)
   (check-regexp-match #rx"resyntax: files skipped, not analysed: 1\n" output)
   (check-regexp-match #rx"\n  [^\n]*resyntax-skip-[0-9]+/hash-unquote[.]rkt\n" output)
   (check-regexp-match #rx"\n    [^\n]*visit is missing original path" output)
   (check-false (regexp-match? #rx"no suggestions" output))))

(test-case "a skipped file inside the checkout is named relative to it, in the listing and the annotation"
  (with-temporary-directory
   (root "resyntax-skip-~a" #:base-dir (simplify-path scripts-dir))
   (define file (build-path root "hash-unquote.rkt"))
   (write-module file "#lang racket/base" hash-unquote)
   (define-values (ok? output) (run-in-actions file))
   (check-false ok?)
   (check-regexp-match #rx"\n  scripts/resyntax-skip-[0-9]+/hash-unquote[.]rkt\n" output)
   (check-regexp-match #rx"\n::error file=scripts/resyntax-skip-[0-9]+/hash-unquote[.]rkt::" output)))

(test-case "a #lang Resyntax does not read is a warning, not a skip"
  (check-analysed "#lang info" info-module))

(test-case "a hash built by a call is analysed"
  (check-analysed "#lang racket/base" hasheq-call))

(test-case "a module requiring cuml and raft is analysed in this shell"
  (check-analysed "#lang racket/base" cuml-module))
