#lang racket/base

(require (only-in cuml/ensemble
                  forest-model-predict
                  random-forest-regressor-predict
                  random-forest-regressor-result-forest)
         (only-in racket/hash hash-union)
         (only-in racket/list first make-list range)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft device-matrix->list* device-vector->list)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "common-data.rkt" columns-of unit-roundoff)
         (only-in "forest-predict-referee.rkt" leaf-values)
         (only-in "forest-sums.rkt" check-values exact-sums? no-slack)
         (only-in "linear-data.rkt" on-matrix)
         (only-in "random-forest-data.rkt" dyadic-weights fitted-parts result->host-forest)
         (only-in "random-forest-laws.rkt" as-dtype check-limits exhaustive limits machine-epsilon)
         (only-in "random-forest-referee.rkt"
                  split-visit?
                  tree-visits
                  visit-id
                  visit-rows
                  visit-share
                  visit-tree)
         (only-in "random-forest-regression-data.rkt"
                  criteria
                  distinct-regression
                  fit-regression
                  grid-regression
                  real-regression
                  regression
                  regression-features
                  regression-rows
                  regression-targets)
         (only-in "random-forest-regression-referee.rkt"
                  bounded
                  bounded-error
                  bounded-value
                  make-training
                  side
                  side-of
                  side-weight
                  split-gain
                  threshold-gains)
         (only-in "random-forest-schedules.rkt" check-schedules weightings))

(provide test-forest-answers
         test-forest-gains
         test-forest-schedules)

(define rows 60)

(define (check-regressions check
                           dt
                           options
                           #:make [make grid-regression]
                           #:rows [n rows]
                           #:weigh [weigh #f]
                           #:seeds [seeds '(0 1)])
  (for ([seed (in-list seeds)])
    (test-case (format "seed ~a, ~e~a" seed options (if weigh ", weighted" ""))
      (define p (make n seed))
      (define weights (and weigh (weigh n seed)))
      (check p (fit-regression p dt options #:weights weights) weights))))

(define (training-of p weights)
  (match-define (regression features targets) p)
  (make-training features targets weights))

(define (visits-of p r)
  (tree-visits (result->host-forest r) (regression-features p)))

(define (predictions r features dt)
  (device-vector->list (random-forest-regressor-predict r (on-matrix features dt))))

(define (fresh-rows seed)
  (regression-features (grid-regression 50 (+ 100 seed))))

(define answer-options
  (list (hasheq 'n-estimators 7) (hasheq 'n-estimators 8 'max-depth 3) (hasheq 'n-estimators 1)))

(define (leaf-of v)
  (match-define (list value) (leaf-values (visit-tree v) (visit-id v)))
  value)

(define (check-leaves check p r weights)
  (define t (training-of p weights))
  (for* ([visits (in-list (visits-of p r))]
         [v (in-list visits)])
    (check-equal? (visit-share v 'data-count) (length (visit-rows v)))
    (unless (split-visit? v)
      (check (leaf-of v) t v))))

(define (weighted-mean t v)
  (match-define (side weight total) (side-of t (visit-rows v)))
  (/ total weight))

(define ((check-exact-leaf dt) leaf t v)
  (check-equal? leaf (inexact->exact (as-dtype dt (weighted-mean t v)))))

;; The rows of a leaf are added up in any order, in float64.
(define (check-rounded-leaf leaf t v)
  (define mean (weighted-mean t v))
  (define roundings (+ (length (visit-rows v)) 3))
  (check-true (<= (abs (- leaf mean)) (* roundings (expt 2 -53) mean))
              (format "~e, not ~e" (exact->inexact leaf) (exact->inexact mean))))

(define (forest-title title dt)
  (format "~a, ~a" title dt))

(define (test-forest-answers dt)
  (test-gpu (forest-title "a prediction is the referee's walk of the trees" dt)
    (for ([options (in-list answer-options)])
      (check-regressions (lambda (_ r _w)
                           (define features (fresh-rows 0))
                           (define X (on-matrix features dt))
                           (define got (map list (predictions r features dt)))
                           (define-values (forest _importances) (fitted-parts r))
                           (check-values (result->host-forest r) features got)
                           (check-equal? (device-matrix->list* (forest-model-predict forest X)) got))
                         dt
                         options)))

  (test-gpu (forest-title "eight trees of whole targets are averaged exactly" dt)
    (check-regressions
     (lambda (_ r _w)
       (define features
         (for/list ([row (in-list (fresh-rows 1))]
                    [i (in-naturals)])
           (append row (list (/ (* 5 i) 8.0)))))
       (define f (result->host-forest r))
       (check-true (exact-sums? f))
       (check-values f features (map list (predictions r features dt)) #:slacks (no-slack features)))
     dt
     (hasheq 'n-estimators 8 'max-depth 20)
     #:make distinct-regression))

  (test-gpu (forest-title "without bootstrap a leaf is its rows' weighted mean, rounded once" dt)
    (for* ([criterion (in-list criteria)]
           [weigh (in-list (list #f dyadic-weights))]
           [more (in-list '(() (max-depth 3) (min-samples-leaf 7)))])
      (check-regressions (lambda (p r w) (check-leaves (check-exact-leaf dt) p r w))
                         dt
                         (apply hash-set* exhaustive 'split-criterion criterion more)
                         #:weigh weigh)))

  (test-gpu (forest-title "trees keep to their limits" dt)
    (for ([options (in-list limits)]
          [criterion (in-cycle criteria)])
      (check-regressions (lambda (p r _w) (check-limits (regression-features p) r options))
                         dt
                         (hash-set options 'split-criterion criterion)
                         #:rows 100
                         #:seeds '(0))))

  (test-gpu (forest-title
             "without limits, a column in the targets' order and a bin for every row predict whole targets"
             dt)
    (check-regressions (lambda (p r _w)
                         (check-equal? (predictions r (regression-features p) dt)
                                       (map exact->inexact (regression-targets p))))
                       dt
                       (hasheq 'bootstrap #f 'max-features #f 'n-estimators 3)
                       #:make distinct-regression
                       #:rows 120))

  (test-gpu (forest-title "equal targets give their value everywhere, and importances of 0" dt)
    (define features (regression-features (grid-regression rows 0)))
    (define (check-constant criterion value)
      (define r
        (fit-regression (regression features (make-list rows value))
                        dt
                        (hasheq 'n-estimators 5 'split-criterion criterion)))
      (define-values (_ importances) (fitted-parts r))
      (check-equal? (predictions r (fresh-rows 0) dt) (make-list 50 (exact->inexact value)))
      (check-equal? importances '(0.0 0.0 0.0 0.0)))
    (for* ([criterion (in-list criteria)]
           [value (in-list '(2.5 1024))])
      (check-constant criterion value))
    (check-constant 'mse 0)
    (check-constant 'mse -3.25)
    (check-constant 'poisson 0)))

(define (unit dt)
  (inexact->exact (unit-roundoff dt)))

(define (check-splits p
                      r
                      weights
                      criterion
                      dt
                      #:sums [sums 0]
                      #:least [least 1]
                      #:to-split [to-split 2]
                      #:floor [floor 0])
  (define t (training-of p weights))
  (define u (unit dt))
  (define whole (side-weight (side-of t (range (regression-rows p)))))
  (for* ([visits (in-list (visits-of p r))]
         [v (in-list visits)]
         #:when (<= to-split (length (visit-rows v))))
    (define share (/ (side-weight (side-of t (visit-rows v))) whole))
    (define candidates (threshold-gains criterion t v #:unit u #:sums sums #:least least))
    (cond
      [(split-visit? v)
       (match-define (bounded gain error) (split-gain criterion t v #:unit u #:sums sums))
       (define most (+ gain error))
       (check-true (< floor (* share most)) (format "a split that gains ~e" (exact->inexact gain)))
       (for ([other (in-list candidates)])
         (match-define (bounded other-gain other-error) other)
         (check-true
          (<= (- other-gain other-error) most)
          (format "gains ~e where ~e could be" (exact->inexact gain) (exact->inexact other-gain))))]
      [else
       (for ([other (in-list candidates)])
         (match-define (bounded gain error) other)
         (check-true (<= (* share (- gain error)) floor)
                     (format "a leaf that may gain ~e" (exact->inexact gain))))])))

(define split-options '(() (min-samples-leaf 4 min-samples-split 9) (min-impurity-decrease 1/64)))

(define (check-split-options criterion dt more #:make make #:weigh [weigh #f] #:sums [sums 0])
  (define options (apply hash-set* exhaustive 'split-criterion criterion more))
  (check-regressions (lambda (p r w)
                       (check-splits p
                                     r
                                     w
                                     criterion
                                     dt
                                     #:sums sums
                                     #:least (hash-ref options 'min-samples-leaf 1)
                                     #:to-split (hash-ref options 'min-samples-split 2)
                                     #:floor (hash-ref options 'min-impurity-decrease 0)))
                     dt
                     options
                     #:make make
                     #:weigh weigh))

;; What each column's splits gain times their rows, as least and most, over the
;; sum of all columns'.
(define (shares ranges)
  (define least (apply + (map car ranges)))
  (define most (apply + (map cdr ranges)))
  (for/list ([r (in-list ranges)])
    (match-define (cons low high) r)
    (if (zero? high)
        r
        (cons (/ low (+ low (- most high))) (/ high (+ high (- least low)))))))

(define (tree-gains visits t criterion columns dt)
  (define gains (make-vector columns (cons 0 0)))
  (for ([v (in-list visits)]
        #:when (split-visit? v))
    (match-define (bounded gain error) (split-gain criterion t v #:unit (unit dt)))
    (define j (visit-share v 'feature))
    (define n (length (visit-rows v)))
    (match-define (cons low high) (vector-ref gains j))
    (vector-set! gains j (cons (+ low (* n (max 0 (- gain error)))) (+ high (* n (+ gain error))))))
  (vector->list gains))

(define (host-importances p r weights criterion dt)
  (define t (training-of p weights))
  (define columns (length (first (regression-features p))))
  (define trees
    (for/list ([visits (in-list (visits-of p r))])
      (shares (tree-gains visits t criterion columns dt))))
  (shares (for/list ([column (in-list (columns-of trees))])
            (cons (apply + (map car column)) (apply + (map cdr column))))))

(define (check-importances p r weights criterion dt)
  (define-values (_ importances) (fitted-parts r))
  (define got (map inexact->exact importances))
  (define ε (machine-epsilon dt))
  (check-true (<= (abs (sub1 (apply + got))) (* (+ (length got) 2) ε)))
  (define roundings (* ε (+ 8 (* 2 (regression-rows p)))))
  (for ([share (in-list got)]
        [range (in-list (host-importances p r weights criterion dt))])
    (match-define (cons low high) range)
    (check-true (<= (* low (- 1 roundings)) share (* high (+ 1 roundings)))
                (format "~e, not from ~e to ~e"
                        (exact->inexact share)
                        (exact->inexact low)
                        (exact->inexact high)))))

(define (test-forest-gains dt)
  (test-gpu (forest-title "an exhaustive fit makes a best split wherever one gains" dt)
    (for* ([criterion (in-list criteria)]
           [more (in-list split-options)]
           [weigh (in-list (list #f dyadic-weights))])
      (check-split-options criterion dt more #:make grid-regression #:weigh weigh)))

  (test-gpu (forest-title "the importances are the gains that the trees show, by rows" dt)
    (for* ([criterion (in-list criteria)]
           [weigh (in-list (list #f dyadic-weights))])
      (check-regressions (lambda (p r w) (check-importances p r w criterion dt))
                         dt
                         (hash-set exhaustive 'split-criterion criterion)
                         #:weigh weigh)))

  (when (eq? dt 'float64)
    (test-gpu "every split's gain is beyond the rounding of whole sums, float64"
      (for ([criterion (in-list criteria)])
        (check-regressions (lambda (p r w)
                             (define t (training-of p w))
                             (for* ([visits (in-list (visits-of p r))]
                                    [v (in-list visits)]
                                    #:when (split-visit? v))
                               (define gain (split-gain criterion t v #:unit (unit dt)))
                               (check-true (> (bounded-value gain) (bounded-error gain)))))
                           dt
                           (hash-set exhaustive 'split-criterion criterion))))

    (test-gpu "real targets are split and averaged to within the rounding of their sums, float64"
      (define sums (* (+ rows rows 1) (expt 2 -53)))
      (for ([criterion (in-list criteria)])
        (check-split-options criterion dt '() #:make real-regression #:sums sums)
        (check-regressions (lambda (p r w) (check-leaves check-rounded-leaf p r w))
                           dt
                           (hasheq 'bootstrap #f 'n-estimators 3 'split-criterion criterion)
                           #:make real-regression)))))

(define (test-forest-schedules dt)
  (define n 200)
  (define p (grid-regression n 3))
  (test-gpu (forest-title "streams, batches and the layout of X do not change a seed's forest" dt)
    (for* ([criterion (in-list criteria)]
           [weighting (in-list (weightings n))])
      (match-define (list weights bootstrap?) weighting)
      (test-case (format "~a, weights ~a, bootstrap ~a" criterion (and weights #t) bootstrap?)
        (define options (hasheq 'n-estimators 4 'bootstrap bootstrap? 'split-criterion criterion))
        (define (fit schedule layout)
          (fit-regression p dt (hash-union options schedule) #:weights weights #:layout layout))
        (check-schedules fit)))))
