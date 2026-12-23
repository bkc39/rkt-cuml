#lang racket/base

(require (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/neighbors-digits.rkt" digits queries)
         (only-in "private/neighbors-recall.rkt" check-recall-bars))

(test-gpu "IVF recall@10 on digits clears its bars in every build"
  (for ([metric (in-list '(euclidean cosine inner-product))])
    (check-recall-bars 'digits (digits) (queries) metric)))
