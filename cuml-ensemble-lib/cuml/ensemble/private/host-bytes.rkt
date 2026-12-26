#lang racket/base

(require (for-syntax racket/base)
         (only-in cuml/core/private/define-who define/who)
         (only-in ffi/unsafe _pointer _uintptr cast ptr-add)
         (only-in raft/unsafe with-release)
         ;; whole-module: it also provides syntax/parse at phase 1
         syntax/parse/define
         (only-in "native.rkt"
                  call/ensemble
                  cuml-ensemble-bytes-create
                  cuml-ensemble-bytes-free
                  cuml-ensemble-bytes-length
                  cuml-ensemble-bytes-read
                  cuml-ensemble-bytes-write))

(provide host-bytes->bytes/who
         host-bytes->uint64
         host-bytes-fill!/who
         with-host-bytes)

;; Copies run in atomic mode, so each is kept short.
(define most-bytes-per-copy (* 4 1024 1024))

(define (create who length)
  (call/ensemble who
                 (lambda ()
                   (define held (cuml-ensemble-bytes-create length))
                   (values (if held 0 1) held))))

(define (copy-in-pieces who copy held bytes)
  (define length (bytes-length bytes))
  (for ([offset (in-range 0 length most-bytes-per-copy)])
    (call/ensemble
     who
     (lambda ()
       (copy held offset (ptr-add bytes offset) (min most-bytes-per-copy (- length offset)))))))

(define/who (host-bytes-fill! who held bytes)
  (copy-in-pieces who cuml-ensemble-bytes-write held bytes))

(define/who (host-bytes->bytes who held)
  (define bytes (make-bytes (call/ensemble who (lambda () (cuml-ensemble-bytes-length held)))))
  (copy-in-pieces who cuml-ensemble-bytes-read held bytes)
  bytes)

(define (host-bytes->uint64 held)
  (cast held _pointer _uintptr))

(define-syntax-parse-rule (with-host-bytes #:who who:expr ([name:id length:expr]) body:expr ...+)
  (with-release #:who who ([name (create who length) cuml-ensemble-bytes-free]) body ...))
