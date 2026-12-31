#lang racket/base

(require (only-in cuml/ensemble
                  forest-model-predict
                  random-forest-classifier-predict
                  random-forest-classifier-predict-log-proba
                  random-forest-classifier-predict-proba
                  random-forest-classifier-result-feature-importances
                  random-forest-classifier-result-forest)
         (only-in racket/dict in-dict)
         (only-in racket/flonum flsingle)
         (only-in racket/list index-of range)
         (only-in racket/match match match-define)
         (only-in racket/math exact-ceiling exact-round)
         (only-in racket/promise delay force)
         (only-in rackunit check-equal? check-not-equal? check-true test-case)
         (only-in raft device-matrix->list* device-vector->list)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in threading ~> ~>>)
         (only-in "common-data.rkt" columns-of unit-roundoff)
         (only-in "forest-sums.rkt" check-values exact-sums? no-slack)
         (only-in "linear-data.rkt" on-matrix)
         (only-in "random-forest-data.rkt"
                  class-counts
                  distinct-problem
                  fit-problem
                  grid-problem
                  problem
                  problem-codes
                  problem-features
                  problem-n-classes
                  result->host-forest)
         (only-in "random-forest-referee.rkt"
                  best-gain
                  exact-log
                  split-visit?
                  tally
                  tree-visits
                  visit
                  visit-depth
                  visit-gain
                  visit-rows
                  visit-share))

(provide as-dtype
         check-limits
         exhaustive
         gain-slack
         limits
         machine-epsilon
         test-forest-laws)

(define two-seeds '(0 1))

(define (machine-epsilon dt)
  (* 2 (inexact->exact (unit-roundoff dt))))

(define (as-dtype dt q)
  (define v (real->double-flonum q))
  (if (eq? dt 'float32)
      (flsingle v)
      v))

;; Every row, every column and every threshold: a fit that host-search can check.
(define exhaustive (hasheq 'n-estimators 2 'bootstrap #f 'max-features #f 'n-streams 1))

(define (check-problems check
                        dt
                        options
                        #:make [make grid-problem]
                        #:rows [rows 60]
                        #:classes [classes class-counts]
                        #:seeds [seeds two-seeds])
  (for* ([k (in-list classes)]
         [seed (in-list seeds)])
    (test-case (format "~a classes, seed ~a, ~e" k seed options)
      (define p (make rows k seed))
      (check p (fit-problem p dt options)))))

(define unlimited (hasheq 'bootstrap #f 'max-features #f 'n-estimators 3))

(define (training-answers p r dt)
  (random-forest-classifier-predict r (on-matrix (problem-features p) dt)))

(define (importances-of r)
  (~>> r
       random-forest-classifier-result-feature-importances
       device-vector->list
       (map inexact->exact)))

(define (fresh-rows k seed)
  (problem-features (grid-problem 50 k (+ 100 seed))))

(define answer-options
  (list (hasheq 'n-estimators 7) (hasheq 'n-estimators 8 'max-depth 3) (hasheq 'n-estimators 1)))

(define (label code)
  (- (* 7 code) 3))

;; A fit, the rows it answers for, their matrix and their probabilities.
(struct answer (result rows X proba))

(define (answered dt)
  (for*/list ([k (in-list class-counts)]
              [options (in-list answer-options)])
    (define p (grid-problem 80 k k))
    (define rows (fresh-rows k k))
    (define X (on-matrix rows dt))
    (define r (fit-problem p dt options #:labels (map label (problem-codes p))))
    (answer r rows X (device-matrix->list* (random-forest-classifier-predict-proba r X)))))

(define (check-answers check answers)
  (for ([a (in-list (force answers))]
        [i (in-naturals)])
    (test-case (format "answer ~a" i)
      (match-define (answer r rows X proba) a)
      (check r rows X proba))))

(define (exponent-of q)
  (define e (- (integer-length (numerator q)) (integer-length (denominator q))))
  (if (< q (expt 2 e))
      (sub1 e)
      e))

(define (ulp dt q)
  (* (machine-epsilon dt) (expt 2 (exponent-of (abs q)))))

(define (log-of? dt got share)
  (match (inexact->exact share)
    [0 (= got -inf.0)]
    [1 (= got 0)]
    [q
     (define want (exact-log q))
     (<= (abs (- (inexact->exact got) want)) (ulp dt want))]))

;; How far below the best a chosen split's gain may be, by the rounding of the
;; two gains that cuML compares. For entropy, to first order in u = eps/2
;; (EntropyGain in objectives.cuh): each term is off by 8u of itself, and the
;; children's terms and the parent's each add up to at most log2 k; their logs'
;; arguments are off by 2u, which is 4u / ln 2 over all; and 3k - 1 additions,
;; whose sums stay in [-1, 1], add u each. Twice that is under this.
(define (gain-slack criterion k dt)
  (define ulps
    (match criterion
      ['gini (min 32 (+ (* 3 k) 12))]
      ['entropy (+ (* 16 (inexact->exact (log k 2))) (* 3 k) 5)]))
  (* ulps (machine-epsilon dt)))

(define (check-splits p r criterion dt #:least [least 1] #:to-split [to-split 2] #:gain [floor 0])
  (match-define (problem rows codes k) p)
  (define columns (map list->vector (columns-of rows)))
  (define classes (list->vector codes))
  (define slack (gain-slack criterion k dt))
  (define n (length rows))
  (for* ([visits (in-list (tree-visits (result->host-forest r) rows))]
         [v (in-list visits)]
         #:when (<= to-split (length (visit-rows v))))
    (define best (or (best-gain criterion v columns classes k #:least least) 0))
    (define weight (/ (length (visit-rows v)) n))
    (cond
      [(split-visit? v)
       (define gain (visit-gain criterion v classes k))
       (check-true (<= (- best gain) slack) (format "gain ~e, best ~e" gain best))
       (check-true (< (- floor slack) (* weight gain)) (format "a split that gains ~e" gain))]
      [else
       (check-true (<= (* weight best) (+ floor slack)) (format "a leaf that may gain ~e" best))])))

(define (normalised xs)
  (define total (apply + xs))
  (if (zero? total)
      xs
      (for/list ([x (in-list xs)])
        (/ x total))))

(define (tree-importances visits codes k columns criterion)
  (define gains (make-vector columns 0))
  (for ([v (in-list visits)]
        #:when (split-visit? v))
    (define j (visit-share v 'feature))
    (define gain (* (visit-gain criterion v codes k) (length (visit-rows v))))
    (vector-set! gains j (+ gain (vector-ref gains j))))
  (normalised (vector->list gains)))

(define (host-importances p r criterion)
  (match-define (problem rows codes k) p)
  (define classes (list->vector codes))
  (define columns (length (columns-of rows)))
  (define trees
    (for/list ([visits (in-list (tree-visits (result->host-forest r) rows))])
      (tree-importances visits classes k columns criterion)))
  (normalised (apply map + trees)))

(define limits
  (for*/list ([bootstrap? (in-list '(#t #f))]
              [more (in-list `((min-samples-leaf 5) (min-samples-leaf 0.07)
                                                    (min-samples-split 11)
                                                    (min-samples-split 0.19)
                                                    (max-depth 1)
                                                    (max-depth 3)
                                                    (max-leaf-nodes 2)
                                                    (max-leaf-nodes 6)
                                                    (min-samples-leaf 4 max-depth 4 max-leaf-nodes 9)
                                                    ,@(if bootstrap?
                                                          '((max-samples 0.5) (max-samples 0.71))
                                                          '())))])
    (apply hash-set* (hasheq 'n-estimators 5 'bootstrap bootstrap? 'n-streams 1) more)))

(define (rows-asked options key least rows)
  (match (hash-ref options key least)
    [(? exact-integer? n) n]
    [share (max least (exact-ceiling (* share rows)))]))

(define (check-limits features r options)
  (define rows (length features))
  (define least (rows-asked options 'min-samples-leaf 1 rows))
  (define to-split (rows-asked options 'min-samples-split 2 rows))
  (define drawn (exact-round (* (hash-ref options 'max-samples 1.0) rows)))
  (for ([visits (in-list (tree-visits (result->host-forest r) features))])
    (define counts
      (for/list ([v (in-list visits)]
                 #:unless (split-visit? v))
        (visit-share v 'data-count)))
    (define split-counts
      (for/list ([v (in-list visits)]
                 #:when (split-visit? v))
        (visit-share v 'data-count)))
    (match-define (cons root _) visits)
    (check-equal? (visit-share root 'data-count) drawn)
    (check-equal? (apply + counts) drawn)
    (check-true (<= least (apply min counts)))
    (check-true (<= to-split (apply min +inf.0 split-counts)))
    (check-true (<= (apply max (map visit-depth visits)) (hash-ref options 'max-depth +inf.0)))
    (check-true (<= (length counts) (hash-ref options 'max-leaf-nodes +inf.0)))))

(define (test-forest-laws dt)
  (define answers
    (delay
      (answered dt)))
  (test-gpu (format "the probabilities are the referee's walk of the trees, ~a" dt)
    (check-answers (lambda (r rows X proba)
                     (check-values (result->host-forest r) rows proba)
                     (~> r
                         random-forest-classifier-result-forest
                         (forest-model-predict X)
                         device-matrix->list*
                         (check-equal? proba)))
                   answers))

  (test-gpu (format "a power of two of pure trees has exact probabilities, ~a" dt)
    (check-problems (lambda (p r)
                      (define rows (fresh-rows (problem-n-classes p) 0))
                      (define wide
                        (for/list ([row (in-list rows)])
                          (append row '(3.0))))
                      (define f (result->host-forest r))
                      (check-true (exact-sums? f))
                      (check-values f
                                    wide
                                    (device-matrix->list*
                                     (random-forest-classifier-predict-proba r (on-matrix wide dt)))
                                    #:slacks (no-slack wide)))
                    dt
                    (hasheq 'n-estimators 8)
                    #:make distinct-problem))

  (test-gpu (format "a label is the first of the likeliest classes, ~a" dt)
    (check-answers (lambda (r _ X proba)
                     (check-equal? (random-forest-classifier-predict r X)
                                   (for/list ([row (in-list proba)])
                                     (label (index-of row (apply max row))))))
                   answers))

  (test-gpu (format "log probabilities are the probabilities' logarithms, ~a" dt)
    (check-answers (lambda (r _ X proba)
                     (define logs
                       (device-matrix->list* (random-forest-classifier-predict-log-proba r X)))
                     (check-equal? (map length logs) (map length proba))
                     (for* ([(got shares) (in-parallel (in-list logs) (in-list proba))]
                            [(v share) (in-parallel (in-list got) (in-list shares))])
                       (check-true (log-of? dt v share) (format "the log of ~e is not ~e" share v))))
                   answers))

  (test-gpu (format "a row's probabilities add up to 1, ~a" dt)
    (check-answers (lambda (r _ _X proba)
                     (define trees (~> r result->host-forest (tree-visits '()) length))
                     (for ([row (in-list proba)])
                       (define exact (map inexact->exact row))
                       (check-true (andmap (lambda (v) (>= v 0)) exact))
                       (check-true (<= (abs (sub1 (apply + exact)))
                                       (* (+ trees 2) (machine-epsilon dt))))))
                   answers))

  (test-gpu (format "without bootstrap a leaf holds its rows' class shares, ~a" dt)
    (for ([options (in-list (list exhaustive (hash-set exhaustive 'max-depth 3)))])
      (check-problems (lambda (p r)
                        (match-define (problem rows codes k) p)
                        (define classes (list->vector codes))
                        (for* ([visits (in-list (tree-visits (result->host-forest r) rows))]
                               [v (in-list visits)])
                          (define held (visit-rows v))
                          (check-equal? (visit-share v 'data-count) (length held))
                          (unless (split-visit? v)
                            (check-equal? (visit-leaf v k)
                                          (for/list ([c (in-vector (tally held classes k))])
                                            (as-dtype dt (/ c (length held))))))))
                      dt
                      options)))

  (test-gpu (format "an exhaustive fit makes a best split wherever one gains, ~a" dt)
    (for* ([(criterion classes) (in-dict (list (cons 'gini class-counts)
                                               (cons 'entropy class-counts)))]
           [more (in-list '(() (min-samples-leaf 4 min-samples-split 9)
                               (min-impurity-decrease 1/64)))])
      (define options (apply hash-set* exhaustive 'split-criterion criterion more))
      (check-problems (lambda (p r)
                        (check-splits p
                                      r
                                      criterion
                                      dt
                                      #:least (hash-ref options 'min-samples-leaf 1)
                                      #:to-split (hash-ref options 'min-samples-split 2)
                                      #:gain (hash-ref options 'min-impurity-decrease 0)))
                      dt
                      options
                      #:classes classes)))

  (test-gpu (format "the importances are the gains that the trees show, ~a" dt)
    (for ([criterion (in-list '(gini entropy))])
      (check-problems (lambda (p r)
                        (define got (importances-of r))
                        (define ε (machine-epsilon dt))
                        (check-true (<= (abs (sub1 (apply + got))) (* (length got) ε)))
                        (for ([v (in-list got)]
                              [want (in-list (host-importances p r criterion))])
                          (check-true (<= (abs (- v want)) (* 64 ε)) (format "~e, not ~e" v want))))
                      dt
                      (hash-set exhaustive 'split-criterion criterion))))

  (test-gpu (format "a forest without a split has no importances, ~a" dt)
    (check-problems (lambda (_ r) (check-equal? (importances-of r) '(0 0 0 0)))
                    dt
                    (hasheq 'min-samples-leaf 31 'n-estimators 3)))

  (test-gpu (format "trees keep to their limits, ~a" dt)
    (for ([options (in-list limits)])
      (check-problems (lambda (p r) (check-limits (problem-features p) r options))
                      dt
                      options
                      #:rows 100
                      #:seeds '(0))))

  (test-gpu (format "without limits a forest of a bin for every row predicts its training labels, ~a"
                    dt)
    (check-problems (lambda (p r) (check-equal? (training-answers p r dt) (problem-codes p)))
                    dt
                    unlimited
                    #:make distinct-problem
                    #:rows 120))

  (test-gpu (format "rows that share a bin share a leaf, and a bin for each tells them apart, ~a" dt)
    (define codes
      (for/list ([i (in-range 200)])
        (modulo i 2)))
    (define alternating (problem (map list (range 200.0)) codes 2))
    (define (relearned n-bins)
      (training-answers alternating
                        (fit-problem alternating dt (hash-set unlimited 'n-bins n-bins))
                        dt))
    (check-not-equal? (relearned 128) codes)
    (check-equal? (relearned 1024) codes))

  (test-gpu (format "a node whose every split gains nothing stays a leaf, ~a" dt)
    (define corners (problem '((0.0 0.0) (0.0 1.0) (1.0 0.0) (1.0 1.0)) '(0 1 1 0) 2))
    (define r (fit-problem corners dt exhaustive))
    (check-equal? (map length (tree-visits (result->host-forest r) (problem-features corners)))
                  '(1 1))))

(define (visit-leaf v k)
  (define start (visit-share v 'leaf-vector-begin))
  (match-define (visit tree _ _ _ _ _) v)
  (for/list ([i (in-range start (+ start k))])
    (vector-ref (hash-ref tree 'leaf-vector) i)))
