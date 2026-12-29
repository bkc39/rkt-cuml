#lang racket/base

(require (only-in racket/list remove-duplicates)
         (only-in racket/match match match-define)
         (only-in rackunit check-equal? check-false test-case)
         (only-in raft device-resources list->device-vector with-device-resources)
         (only-in raft/tests/private/gpu test-gpu)

         (only-in "private/random-forest-data.rkt"
                  dyadic-weights
                  fit-problem
                  grid-problem
                  grown-of
                  problem-codes))

(define dtypes '(float32 float64))
(define rows 200)

(define (real-weights n)
  (for/list ([i (in-range n)])
    (/ 1.0 (+ 1 (modulo (* 7 i) 11)))))

(define (check-one-forest forests)
  (check-equal? (length (remove-duplicates forests)) 1))

(define schedules
  '((1 1 row-major) (1 4096 col-major) (2 7 row-major) (4 100 col-major) (4 4096 row-major)))

(define weightings
  (list (list #f #t)
        (list #f #f)
        (list (real-weights rows) #t)
        (list (dyadic-weights rows 5 #:zeros? #t) #f)))

(test-gpu "streams, batches and the layout of X do not change a seed's forest"
  (for* ([dt (in-list dtypes)]
         [(weighting k) (in-parallel (in-list weightings) (in-list '(2 10 3 10)))])
    (match-define (list weights bootstrap?) weighting)
    (test-case (format "~a, ~a classes, weights ~a, bootstrap ~a" dt k (and weights #t) bootstrap?)
      (define p (grid-problem rows k 3))
      (define options (hasheq 'n-estimators 6 'bootstrap bootstrap?))
      (check-one-forest
       (for/list ([schedule (in-list schedules)])
         (match-define (list streams batch layout) schedule)
         (grown-of (fit-problem p
                                dt
                                (hash-set* options 'n-streams streams 'max-batch-size batch)
                                #:weights weights
                                #:layout layout)))))))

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
  (define fits
    (for/list ([i (in-range 2)])
      (lambda (resources)
        (grown-of (fit-problem (grid-problem 400 3 i)
                               'float32
                               (hasheq 'n-estimators 8 'random-state i 'resources resources))))))
  (define (alone fit)
    (with-device-resources ([r (device-resources)])
      (fit r)))
  (define in-turn (map alone fits))
  (for ([_ (in-range 3)])
    (define got (make-vector (length fits) #f))
    (define threads
      (for/list ([fit (in-list fits)]
                 [i (in-naturals)])
        (thread (lambda () (vector-set! got i (alone fit))))))
    (for-each thread-wait threads)
    (check-equal? (vector->list got) in-turn)))
