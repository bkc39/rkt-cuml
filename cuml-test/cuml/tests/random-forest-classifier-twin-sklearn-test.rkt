#lang racket/base

(require (only-in cuml random-forest-classifier-model)
         (only-in cuml/estimator predict)
         (only-in racket/list first partition range)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-true test-case)
         (only-in threading ~>)
         (only-in "private/common-data.rkt" columns-of seeded)
         (only-in "private/linear-data.rkt" dtypes on-matrix)
         (only-in "private/python-env.rkt" test-twin)
         (only-in "private/random-forest-data.rkt"
                  class-counts
                  distinct-problem
                  problem
                  problem-features
                  result->host-forest)
         (only-in "private/random-forest-laws.rkt" exhaustive gain-slack)
         (only-in "private/random-forest-referee.rkt" tree-visits visit visit-gain)
         (only-in "private/random-forest-twin-data.rkt"
                  fitted
                  fixture
                  problem->fixture
                  sklearn-answers
                  trial))

(define random-state (random 4294967087))

(define distinct
  (for*/list ([k (in-list class-counts)]
              [seed (in-list '(0 1 2))])
    (define p (distinct-problem 100 k seed))
    (problem->fixture (string->symbol (format "k~a-~a" k seed)) p (problem-features p))))

(define (trials-of fixtures)
  (for*/list ([f (in-list fixtures)]
              [criterion (in-list '(gini entropy))])
    (trial f (hash-set* exhaustive 'split-criterion criterion 'random-state random-state) #f)))

(define (for-each-trial fixtures check)
  (define trials (trials-of fixtures))
  (for ([dt (in-list dtypes)])
    (for ([t (in-list trials)]
          [theirs (in-list (sklearn-answers dt trials))])
      (match-define (trial (fixture name _ _ _ _) options _) t)
      (test-case (format "~a ~a ~a, random-state ~a"
                         name
                         dt
                         (hash-ref options 'split-criterion)
                         random-state)
        (check dt t (fitted dt t) theirs)))))

(define (check-labels dt t rf theirs)
  (match-define (trial (fixture _ _ _ _ query) _ _) t)
  (define ours (predict rf (on-matrix query dt)))
  (check-equal? ours (hash-ref theirs 'predict))
  ours)

(define (split-rows rows feature threshold)
  (define columns (map list->vector (columns-of rows)))
  (define column (list-ref columns feature))
  (define all (range (length rows)))
  (define-values (left right) (partition (lambda (i) (<= (vector-ref column i) threshold)) all))
  (visit #f 0 0 all left right))

(test-twin "scikit-learn's trees and ours learn the training labels, and gain as much at the root"
  (for-each-trial distinct
                  (lambda (dt t rf theirs)
                    (match-define (trial (fixture _ rows _ codes _) options _) t)
                    (define criterion (hash-ref options 'split-criterion))
                    (define classes (list->vector codes))
                    (define k (add1 (apply max codes)))
                    (check-equal? (check-labels dt t rf theirs) codes)
                    (define (gain v)
                      (visit-gain criterion v classes k))
                    (define visits
                      (~> rf random-forest-classifier-model result->host-forest (tree-visits rows)))
                    (for ([tree (in-list visits)]
                          [feature (in-list (hash-ref theirs 'features))]
                          [threshold (in-list (hash-ref theirs 'thresholds))])
                      (define ours (gain (first tree)))
                      (define sklearns (gain (split-rows rows feature threshold)))
                      (check-true (<= (abs (- ours sklearns)) (gain-slack criterion k dt))
                                  (format "~e, not ~e" ours sklearns))))))

(define (box corner)
  (for/list ([_ (in-range 40)])
    (for/list ([c (in-list corner)])
      (+ c (/ (random 65) 16.0)))))

(define (within rows)
  (define ranges
    (for/list ([column (in-list (columns-of rows))])
      (cons (apply min column) (apply max column))))
  (append (list (map car ranges) (map cdr ranges))
          (for/list ([_ (in-range 100)])
            (for/list ([r (in-list ranges)])
              (match-define (cons low high) r)
              (+ low (* (/ (random 257) 256) (- high low)))))))

(define (blobs seed)
  (seeded seed
          (lambda ()
            (define low (box '(0.0 -8.0 3.0)))
            (define high (box '(4.25 -3.5 20.0)))
            (define codes (append (map (lambda (_) 0) low) (map (lambda (_) 1) high)))
            (problem->fixture (string->symbol (format "blobs~a" seed))
                              (problem (append low high) codes 2)
                              (append (within low) (within high))))))

(test-twin "scikit-learn and ours give a point inside a blob's box that blob's label"
  (for-each-trial (map blobs '(0 1 2))
                  (lambda (dt t rf theirs)
                    (check-equal? (check-labels dt t rf theirs)
                                  (for*/list ([blob (in-list '(0 1))]
                                              [_ (in-range 102)])
                                    blob)))))
