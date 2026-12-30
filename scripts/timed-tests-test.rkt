#lang racket/base

(require (only-in racket/match match-define)
         racket/runtime-path
         (only-in rackunit check-equal? check-regexp-match test-case)
         (only-in "../lint/private/modules.rkt" with-temporary-directory write-module)
         (only-in "private/gate-run.rkt" run-gate))

(define-runtime-path timed-tests "timed-tests.sh")

(define (timed-run root modules bounds)
  (define files
    (for/list ([forms (in-list modules)]
               [letter (in-string "abc")])
      (define file (build-path root (format "~a-test.rkt" letter)))
      (write-module file "#lang racket/base" forms)
      (path->string file)))
  (parameterize ([current-environment-variables
                  (environment-variables-copy (current-environment-variables))])
    (for ([(name seconds) (in-hash bounds)])
      (putenv name (number->string seconds)))
    (apply run-gate (path->string timed-tests) files)))

(define clean '((require rackunit) (check-true #t)))

(define rows
  `(("a clean file passes" (,clean) #t #rx"timed-tests: 0 files over 45 s, limit 60 s")
    ("a failed check fails" (((require rackunit) (check-true #f)) ,clean) #f #rx"FAILURE")
    ("a crash fails" (((error "boom")) ,clean) #f #rx"boom")
    ("a killed child fails" (((require racket/system) (system "kill -9 $PPID")) ,clean)
                            #f
                            #rx"b-test")))

(for ([row (in-list rows)])
  (match-define (list name modules passes? pattern) row)
  (test-case name
    (with-temporary-directory (root "timed-tests-~a")
                              (match-define (list passed? output)
                                (timed-run root modules (hash "TIMED_TESTS_LIMIT" 60)))
                              (check-equal? passed? passes? output)
                              (check-regexp-match pattern output))))

(test-case "a file over the limit fails"
  (with-temporary-directory (root "timed-tests-~a")
                            (match-define (list passed? output)
                              (timed-run root '(((sleep 60))) (hash "TIMED_TESTS_LIMIT" 3)))
                            (check-equal? passed? #f output)
                            (check-regexp-match #rx"timeout after 3 seconds.*limit 3 s" output)))

(test-case "a file after output without its newline is charged its own time"
  (with-temporary-directory (root "timed-tests-~a")
                            (match-define (list passed? output)
                              (timed-run root
                                         '(((display "no newline")) ((sleep 4)))
                                         (hash "TIMED_TESTS_LIMIT" 60 "TIMED_TESTS_SLOW" 3)))
                            (check-equal? passed? #t output)
                            (check-regexp-match #rx"no newlineraco test: " output)
                            (check-regexp-match #rx"\nslow: [0-9]+ s [^\n]*b-test.rkt\n" output)))
