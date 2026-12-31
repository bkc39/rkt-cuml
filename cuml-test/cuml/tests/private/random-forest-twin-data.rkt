#lang racket/base

(require (for-syntax racket/base)
         (only-in cuml random-forest-classifier random-forest-classifier-model)
         (only-in cuml/ensemble random-forest-classifier-result)
         (only-in cuml/ensemble/private/native libcuml-version)
         (only-in cuml/estimator
                  estimator-set-params
                  fit
                  predict
                  predict-log-proba
                  predict-proba
                  score)
         (only-in json json-null)
         (only-in net/base64 base64-decode)
         (only-in racket/list cartesian-product first remove-duplicates)
         (only-in racket/match match* match-define struct*)
         (only-in racket/runtime-path define-runtime-path)
         (only-in racket/sequence in-slice)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft device-matrix->list* device-vector->list)
         (only-in threading ~>)
         (only-in "common-data.rkt" on-vector seeded)
         (only-in "linear-data.rkt" on-matrix)
         (only-in "logistic-data.rkt" lr-case-X lr-case-y)
         (only-in "python-env.rkt"
                  floats->bits
                  matrix->bits
                  or-null
                  python-sklearn-version
                  test-twin
                  twin-default-params
                  twin-results)
         (only-in "random-forest-data.rkt"
                  dyadic-weights
                  grid-problem
                  grown-bytes
                  grown-of
                  problem
                  problem-features
                  real-weights)
         (only-in "real-logistic-data.rkt" labelled labelled-set))

(provide (struct-out fixture)
         (struct-out trial)
         answers
         bytes-in
         check-own-forests
         check-python
         check-python-twins
         doubled-rows
         fitted
         fixtures
         forest-bytes
         forest-params
         options-of
         problem->fixture
         python-answers
         query-rows
         rows
         shared-options
         sklearn-answers
         test-option-twins
         test-real-twins
         test-weighted-twins)

(define-runtime-path script "../python/random_forest_twin.py")

(struct fixture (name features labels codes query))

(struct trial (fixture options weights))

(define rows 80)
(define query-rows 60)

(define (problem->fixture name p query)
  (match-define (problem features codes _) p)
  (fixture name features codes codes query))

(define (fixture-columns f)
  (length (first (fixture-features f))))

(define (doubled-rows features seed)
  (seeded seed
          (lambda ()
            (for/list ([row (in-list features)])
              (append row (map (lambda (v) (+ v (random))) row))))))

(define (doubled-problem n k seed)
  (define p (grid-problem n k seed))
  (struct-copy problem p [features (doubled-rows (problem-features p) seed)]))

(define (synthetic k)
  (problem->fixture (string->symbol (format "k~a" k))
                    (doubled-problem rows k k)
                    (problem-features (doubled-problem query-rows k (+ 100 k)))))

(define fixtures (map synthetic '(2 3 10)))

(define shared-options
  '((max-depth 3) (max-leaf-nodes 6)
                  (max-features log2)
                  (max-features 4)
                  (max-features 0.7)
                  (n-bins 5)
                  (min-samples-leaf 4)
                  (min-samples-leaf 0.07)
                  (min-samples-split 11)
                  (min-samples-split 0.19)
                  (min-impurity-decrease 0.015625)
                  (bootstrap #f)
                  (max-samples 0.6)
                  (random-state 1)
                  (random-state 4294967295)))

(define options
  (list* '()
         '(split-criterion entropy)
         '(max-features #f)
         '(class-weight balanced)
         '(class-weight #hash((0 . 3.0) (1 . 0.25)))
         shared-options))

(define (options-of more)
  (apply hash-set* (hasheq 'n-estimators 4) more))

(define option-trials
  (for/list ([chosen (in-list (cartesian-product fixtures options))]
             [streams (in-cycle '(1 4 4))])
    (match-define (list f more) chosen)
    (trial f (hash-set (options-of more) 'n-streams streams) #f)))

(define weightings
  (list (list (real-weights rows) '())
        (list (real-weights rows) '(class-weight balanced))
        (list (real-weights rows) '(class-weight #hash((0 . 0.3)) max-samples 0.6))
        (list (dyadic-weights rows 6 #:zeros? #t) '(bootstrap #f))
        (list (dyadic-weights rows 7)
              '(bootstrap #f class-weight #hash((1 . 0.5)) split-criterion entropy max-leaf-nodes 9))
        (list #f '(max-batch-size 7))))

(define weighted-trials
  (for*/list ([f (in-list fixtures)]
              [weighting (in-list weightings)])
    (match-define (list weights more) weighting)
    (trial f (options-of more) weights)))

(define (python-name name)
  (~> name symbol->string (regexp-replace* #rx"-" _ "_")))

;; (m + 1/2) / d asks cuML for m columns, where the m / d that Python sends for
;; an integer can ask for m - 1. cuML refuses a ratio above 1.
(define (python-value key v columns)
  (match* (key v)
    [('bootstrap _) v]
    [(_ #f) (json-null)]
    [('max-features (? exact-integer? m)) (exact->inexact (min 1 (/ (+ m 1/2) columns)))]
    [(_ (? symbol?)) (python-name v)]
    [(_ (? hash?))
     (for/list ([(label weight) (in-hash v)])
       (list label weight))]
    [(_ _) v]))

(define (python-settings t)
  (define columns (fixture-columns (trial-fixture t)))
  (for/hasheq ([(key v) (in-hash (trial-options t))])
    (values (string->symbol (python-name key)) (python-value key v columns))))

(define (request op dt t settings)
  (match-define (trial f _ weights) t)
  (hasheq 'op op
          'dtype (symbol->string dt)
          'fixture (symbol->string (fixture-name f))
          'settings (settings t)
          'weights (or-null (and weights (floats->bits dt weights)))))

(define (sent dt f)
  (hasheq 'columns (fixture-columns f)
          'X (matrix->bits dt (fixture-features f))
          'y (fixture-codes f)
          'query (matrix->bits dt (fixture-query f))))

(define (answers op dt trials #:settings [settings python-settings] #:expected-sklearn [sklearn #f])
  (twin-results script
                (for/list ([t (in-list trials)])
                  (request op dt t settings))
                #:fixtures (for/hasheq ([t (in-list trials)])
                             (define f (trial-fixture t))
                             (values (fixture-name f) (sent dt f)))
                #:expected-cuml libcuml-version
                #:expected-sklearn sklearn))

(define (sklearn-answers dt trials #:op [op "sklearn-fit"])
  (answers op
           dt
           trials
           #:settings (lambda (t) (hash-remove (python-settings t) 'n_streams))
           #:expected-sklearn python-sklearn-version))

(define (bytes-in theirs)
  (~> theirs (hash-ref 'bytes) string->bytes/latin-1 base64-decode))

(define (python-answers dt trials #:settings [settings python-settings])
  (answers "cuml-fit" dt trials #:settings settings))

(define (forest-params unbound #:op [op "params"])
  (twin-default-params script #:op op #:unbound unbound #:expected-cuml libcuml-version))

(define (fitted dt t)
  (match-define (trial (struct* fixture ([features features] [labels labels])) options weights) t)
  (fit (estimator-set-params (random-forest-classifier) options)
       (on-matrix features dt)
       labels
       #:sample-weight (on-vector weights dt)))

(define (forest-bytes rf)
  (~> rf random-forest-classifier-model grown-of grown-bytes))

(define (check-python dt t theirs)
  (match-define (trial (fixture _ features labels _ query) _ _) t)
  (define rf (fitted dt t))
  (match-define (struct* random-forest-classifier-result
                         ([classes classes] [feature-importances importances]))
    (random-forest-classifier-model rf))
  (define Q (on-matrix query dt))
  (define (bits answer)
    (~> (answer rf Q) device-matrix->list* (matrix->bits dt _)))
  (check-true (equal? (forest-bytes rf) (bytes-in theirs)) "the forests differ")
  (check-equal? (floats->bits dt (device-vector->list importances))
                (hash-ref theirs 'importances_bits))
  (check-equal? (bits predict-proba) (hash-ref theirs 'proba_bits))
  (check-equal? (bits predict-log-proba) (hash-ref theirs 'log_proba_bits))
  (check-equal? (predict rf Q)
                (map (lambda (code) (list-ref classes code)) (hash-ref theirs 'predict)))
  (check-equal? (score rf (on-matrix features dt) labels) (hash-ref theirs 'score)))

(define (check-python-twins dt trials all-theirs #:check [check check-python])
  (for ([t (in-list trials)]
        [theirs (in-list all-theirs)])
    (match-define (trial (struct* fixture ([name name])) options weights) t)
    (test-case (format "~a ~a ~e~a" name dt options (if weights ", weighted" ""))
      (check dt t theirs))))

(define (check-own-forests all-theirs size)
  (for ([forests (in-slice size (map bytes-in all-theirs))])
    (check-equal? (length (remove-duplicates forests)) size)))

(define (test-option-twins dt names)
  (define trials
    (for/list ([t (in-list option-trials)]
               #:when (memq (fixture-name (trial-fixture t)) names))
      t))
  (test-twin (format "each option grows Python's forest, and one of its own, ~a ~a" names dt)
    (define all-theirs (python-answers dt trials))
    (check-python-twins dt trials all-theirs)
    (check-equal? (length trials) (* (length names) (length options)))
    (check-own-forests all-theirs (length options))))

(define (test-weighted-twins dt)
  (test-twin (format "weights and batches grow Python's forest, ~a" dt)
    (check-python-twins dt weighted-trials (python-answers dt weighted-trials))))

(define (real name response . excluded)
  (match-define (labelled c labels _) (labelled-set name response excluded))
  (define X (lr-case-X c))
  (fixture name X labels (lr-case-y c) X))

(define real-options
  '(() (n-estimators 10 split-criterion entropy bootstrap #f max-depth 6 max-features 3)
       (n-estimators 10 class-weight balanced max-leaf-nodes 12 random-state 42)))

(define (test-real-twins dt)
  (test-twin (format "breast cancer, iris and wine grow Python's forests, ~a" dt)
    (define trials
      (for*/list ([f (in-list (list (real 'breast-cancer "diagnosis" "id")
                                    (real 'iris "species")
                                    (real 'wine "cultivar")))]
                  [options (in-list real-options)])
        (trial f (apply hasheq options) #f)))
    (check-python-twins dt trials (python-answers dt trials))))
