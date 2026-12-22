#lang racket/base

(require (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-kneighbors-graph)
         (only-in racket/function negate)
         (only-in racket/list append* splitf-at)
         (only-in raft device-matrix->list* list*->device-matrix)
         (only-in "cuml-error.rkt" check-cuml-error))

(provide call-search
         fit-search
         keyword-call
         on
         refused
         search-prefix
         searches)

(define (refused message thunk)
  (check-cuml-error 'logic message thunk))

(define searches (list nearest-neighbors-kneighbors nearest-neighbors-kneighbors-graph))

(define (search-prefix search-with)
  (string-append (symbol->string (object-name search-with)) ": "))

(define (on xs dt)
  (list*->device-matrix xs #:dtype dt))

(define (keyword-call proc kws . args)
  (define sorted (sort kws keyword<? #:key car))
  (keyword-apply proc (map car sorted) (map cdr sorted) args))

(define (call-search search-with fitted . more)
  (define-values (args kws) (splitf-at more (negate pair?)))
  (apply keyword-call search-with (append* kws) fitted args))

(define (fit-search X Q kws #:dtype [dt 'float32])
  (define r (keyword-call nearest-neighbors-fit kws (on X dt)))
  (define-values (D I) (nearest-neighbors-kneighbors r (and Q (on Q dt))))
  (values (device-matrix->list* D) (device-matrix->list* I)))
