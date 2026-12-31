#lang racket/base

(require (only-in racket/list remove-duplicates)
         (only-in racket/match match match-define)
         (only-in rackunit check-equal? check-false test-case)
         (only-in raft list->device-vector)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/random-forest-data.rkt"
                  check-one-forest
                  fit-problem
                  grid-problem
                  grown-of
                  problem-codes)
         (only-in "private/random-forest-schedules.rkt" check-schedules check-threads weightings))

(define dtypes '(float32 float64))
(define rows 200)

(test-gpu "streams, batches and the layout of X do not change a seed's forest"
  (for* ([dt (in-list dtypes)]
         [(weighting k) (in-parallel (in-list (weightings rows)) (in-list '(2 10 3 10)))])
    (match-define (list weights bootstrap?) weighting)
    (test-case (format "~a, ~a classes, weights ~a, bootstrap ~a" dt k (and weights #t) bootstrap?)
      (define p (grid-problem rows k 3))
      (check-schedules (lambda (schedule layout)
                         (fit-problem p
                                      dt
                                      (hash-set* schedule 'n-estimators 6 'bootstrap bootstrap?)
                                      #:weights weights
                                      #:layout layout))))))

(test-gpu "another seed is another forest, and the default seed is 0"
  (define p (grid-problem rows 3 1))
  (define (grow . options)
    (grown-of (fit-problem p 'float32 (apply hasheq 'n-streams 1 'n-estimators 5 options))))
  (check-one-forest (list (grow) (grow 'random-state 0)))
  (check-equal?
   (length (remove-duplicates (for/list ([seed (in-list (list 0 1 (expt 2 32) (sub1 (expt 2 64))))])
                                (grow 'random-state seed))))
   4))

(test-gpu "a seed of #f is drawn from current-pseudo-random-generator"
  (define p (grid-problem rows 3 1))
  (define (grow seed)
    (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
      (random-seed seed)
      (define (draw)
        (grown-of (fit-problem p 'float32 (hasheq 'n-estimators 5 'random-state #f))))
      (list (draw) (draw))))
  (match-define (and first-pair (list a b)) (grow 11))
  (check-false (equal? a b))
  (check-equal? (grow 11) first-pair))

(test-gpu "a list and every dtype of labels give one forest"
  (define p (grid-problem rows 3 4))
  (define codes (problem-codes p))
  (define (grow labels)
    (grown-of (fit-problem p 'float32 (hasheq 'n-streams 1 'n-estimators 5) #:labels labels)))
  (check-one-forest (list* (grow codes)
                           (grow (for/list ([c (in-list codes)])
                                   (match c
                                     [0 "a"]
                                     [1 "b"]
                                     [2 "c"])))
                           (for/list ([dt (in-list '(int32 int64 float32 float64))])
                             (grow (list->device-vector codes #:dtype dt))))))

(test-gpu "threads that fit at once get the forests that they get in turn"
  (check-threads (for/list ([i (in-range 2)])
                   (lambda (resources)
                     (fit-problem (grid-problem 400 3 i)
                                  'float32
                                  (hasheq 'n-estimators 8 'random-state i 'resources resources))))))
