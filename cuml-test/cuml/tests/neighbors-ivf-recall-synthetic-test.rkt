#lang racket/base

(require (only-in racket/list split-at)
         (only-in racket/match match-define)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" seeded)
         (only-in "private/neighbors-data.rkt" kind-rows)
         (only-in "private/neighbors-recall.rkt" check-recall-bars))

(define (rows-of kind d seed)
  (split-at (seeded seed (lambda () (kind-rows kind 4200 d))) 4000))

(test-gpu "IVF recall@10 on seeded synthetic rows clears its bars in every build"
  (for ([data (in-list '((uniform 16) (clustered 32) (normal 8)))]
        [seed (in-naturals 51)])
    (match-define (list name d) data)
    (define-values (X Q) (rows-of name d seed))
    (check-recall-bars name X Q 'euclidean)))
