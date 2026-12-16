#lang racket/base

(require racket/runtime-path
         (only-in racket/file make-directory*)
         (only-in rackunit check-false check-regexp-match check-true test-case)
         (only-in "../lint/private/modules.rkt" with-temporary-directory write-module)
         (only-in "private/run-resyntax.rkt" run-resyntax))

(define-runtime-path checkout-dir "..")

(define-runtime-path fake-resyntax "fixtures/fake-resyntax-skip")

(define scratch-dir (build-path (simplify-path checkout-dir) ".scratch"))

(define hash-unquote '((define x 1) (list `#hasheq((a . ,x)))))

(define hasheq-call '((define x 1) (list (hasheq 'a x))))

(define info-module '((define collection "fixture")))

(define cuml-module
  '((require (only-in cuml exn:fail:cuml?)
             (only-in raft dtype))
    (list exn:fail:cuml? dtype)))

(define (run-module language forms #:name [name "module.rkt"] #:base-dir [base-dir #f])
  (with-temporary-directory (root "resyntax-skip-~a" #:base-dir base-dir)
                            (define file (build-path root name))
                            (write-module file language forms)
                            (parameterize ([current-environment-variables
                                            (environment-variables-copy
                                             (current-environment-variables))])
                              (putenv "GITHUB_ACTIONS" "true")
                              (run-resyntax file))))

(define (check-passed language forms)
  (define-values (ok? output) (run-module language forms))
  (check-true ok? output)
  (check-false (regexp-match? #rx"files skipped" output) output)
  (check-false (regexp-match? #rx"::error" output) output)
  output)

(define (check-analysed language forms)
  (check-regexp-match #rx"analyzing [^\n]*resyntax-skip-[0-9]+/module[.]rkt\n"
                      (check-passed language forms)))

(define (check-skipped name #:base-dir [base-dir #f])
  (define-values (ok? output) (run-module "#lang racket/base" hash-unquote #:name name #:base-dir base-dir))
  (check-false ok? output)
  (check-regexp-match #rx"resyntax: files skipped, not analysed: 1\n" output)
  (check-regexp-match #rx"\n    [^\n]*visit is missing original path" output)
  (check-false (regexp-match? #rx"no suggestions" output) output)
  output)

(test-case "a file Resyntax skips fails the lane, named with its error"
  (check-regexp-match #rx"\n  [^\n]*resyntax-skip-[0-9]+/hash-unquote[.]rkt\n"
                      (check-skipped "hash-unquote.rkt")))

(define (run-faked file error)
  (parameterize ([current-environment-variables
                  (environment-variables-copy (current-environment-variables))])
    (putenv "PATH" (format "~a:~a" (path->string fake-resyntax) (getenv "PATH")))
    (putenv "FAKE_RESYNTAX_FILE" file)
    (putenv "FAKE_RESYNTAX_ERROR" error)
    (run-resyntax (string->path file))))

(test-case "a skip is read from Resyntax's error line, whatever the file's extension"
  (define-values (ok? output) (run-faked "/nowhere/module.rktl" "macro expansion"))
  (check-false ok? output)
  (check-regexp-match #rx"files skipped, not analysed: 1\n  /nowhere/module[.]rktl\n" output))

(test-case "a skipping line without Resyntax's error line is not a skip"
  (define-values (ok? output) (run-faked "/nowhere/module.rkt" ""))
  (check-true ok? output)
  (check-false (regexp-match? #rx"files skipped" output) output))

(test-case "a skipped file inside the checkout is named relative to it, in the listing and the annotation"
  (make-directory* scratch-dir)
  (define output (check-skipped "hash-unquote.rkt" #:base-dir scratch-dir))
  (check-regexp-match #rx"\n  [.]scratch/resyntax-skip-[0-9]+/hash-unquote[.]rkt\n" output)
  (check-regexp-match #rx"\n::error file=[.]scratch/resyntax-skip-[0-9]+/hash-unquote[.]rkt::" output))

(test-case "a #lang Resyntax does not read is a warning, not a skip"
  (check-regexp-match #rx"skipping [^\n]*module[.]rkt because it's written in #lang info"
                      (check-passed "#lang info" info-module)))

(test-case "a hash built by a call is analysed"
  (check-analysed "#lang racket/base" hasheq-call))

(test-case "a module requiring cuml and raft is analysed in this shell"
  (check-analysed "#lang racket/base" cuml-module))
