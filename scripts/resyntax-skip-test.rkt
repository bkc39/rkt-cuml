#lang racket/base

(require (only-in racket/file make-directory*)
         racket/runtime-path
         (only-in rackunit
                  check-exn
                  check-false
                  check-regexp-match
                  check-true
                  exn:test:check?
                  test-case)
         (only-in "../lint/private/modules.rkt" with-temporary-directory write-module)
         (only-in "private/run-resyntax.rkt" check-no-match run-resyntax with-environment))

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
                            (with-environment (["GITHUB_ACTIONS" "true"]) (run-resyntax file))))

(define (run-faked file error)
  (with-environment (["PATH" (format "~a:~a" (path->string fake-resyntax) (getenv "PATH"))]
                     ["FAKE_RESYNTAX_FILE" file]
                     ["FAKE_RESYNTAX_ERROR" error])
                    (run-resyntax (string->path file))))

(define (check-passed ok? output)
  (check-true ok? output)
  (check-no-match #rx"files skipped" output)
  (check-no-match #rx"::error" output))

(define (check-analysed ok? output)
  (check-passed ok? output)
  (check-regexp-match #rx"analyzing [^\n]*resyntax-skip-[0-9]+/module[.]rkt\n" output))

(define (check-skipped ok? output)
  (check-false ok? output)
  (check-regexp-match #rx"resyntax: files skipped, not analysed: 1\n" output)
  (check-regexp-match #rx"\n    [^\n]*visit is missing original path" output)
  (check-no-match #rx"no suggestions" output))

(test-case "a check-no-match failure names the pattern and the output"
  (check-exn (lambda (e)
               (and (exn:test:check? e)
                    (regexp-match? #rx"#rx\"sk[.]p\" matched the output:\nskip me" (exn-message e))))
             (lambda () (check-no-match #rx"sk.p" "skip me"))))

(test-case "a file Resyntax skips fails the lane, named with its error"
  (define-values (ok? output) (run-module "#lang racket/base" hash-unquote #:name "hash-unquote.rkt"))
  (check-skipped ok? output)
  (check-regexp-match #rx"\n  [^\n]*resyntax-skip-[0-9]+/hash-unquote[.]rkt\n" output))

(test-case "a skip is read from Resyntax's error line, whatever the file's extension"
  (define-values (ok? output) (run-faked "/nowhere/module.rktl" "macro expansion"))
  (check-false ok? output)
  (check-regexp-match #rx"files skipped, not analysed: 1\n  /nowhere/module[.]rktl\n" output))

(test-case "a skipping line without Resyntax's error line is not a skip"
  (define-values (ok? output) (run-faked "/nowhere/module.rkt" ""))
  (check-true ok? output)
  (check-no-match #rx"files skipped" output))

(test-case "a skipped file inside the checkout is named relative to it, in the listing and the annotation"
  (make-directory* scratch-dir)
  (define-values (ok? output)
    (run-module "#lang racket/base" hash-unquote #:name "hash-unquote.rkt" #:base-dir scratch-dir))
  (check-skipped ok? output)
  (check-regexp-match #rx"\n  [.]scratch/resyntax-skip-[0-9]+/hash-unquote[.]rkt\n" output)
  (check-regexp-match #rx"\n::error file=[.]scratch/resyntax-skip-[0-9]+/hash-unquote[.]rkt::"
                      output))

(test-case "a #lang Resyntax does not read is a warning, not a skip"
  (define-values (ok? output) (run-module "#lang info" info-module))
  (check-passed ok? output)
  (check-regexp-match #rx"skipping [^\n]*module[.]rkt because it's written in #lang info" output))

(test-case "a hash built by a call is analysed"
  (define-values (ok? output) (run-module "#lang racket/base" hasheq-call))
  (check-analysed ok? output))

(test-case "a module requiring cuml and raft is analysed in this shell"
  (define-values (ok? output) (run-module "#lang racket/base" cuml-module))
  (check-analysed ok? output))
