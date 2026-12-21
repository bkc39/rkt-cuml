#lang racket/base

(require (only-in racket/list drop take)
         (only-in racket/match match-define)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-data.rkt" clustered-rows normal-rows seeded uniform-rows)
         (only-in "private/neighbors-recall.rkt" check-recall-bars))

(define (rows-of make d seed)
  (define all (seeded seed (lambda () (make 4200 d))))
  (values (take all 4000) (drop all 4000)))

(test-gpu "IVF recall@10 on seeded synthetic rows clears its bars in every build"
  (for ([data (in-list `((uniform ,uniform-rows 16) (clustered ,clustered-rows 32)
                                                    (normal ,normal-rows 8)))]
        [seed (in-naturals 51)])
    (match-define (list name make d) data)
    (define-values (X Q) (rows-of make d seed))
    (check-recall-bars name X Q 'euclidean)))
