#lang racket/base

(require (only-in cuml native-model-release!)
         (only-in cuml/ensemble
                  bytes->forest-model
                  forest-model->bytes
                  forest-model-dtype
                  forest-model-n-features
                  forest-model-n-outputs
                  forest-model-n-trees)
         (only-in cuml/ensemble/private/native libcuml-version)
         (only-in net/base64 base64-decode base64-encode)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in rackunit check-equal? check-true test-case)
         (only-in "private/forest-data.rkt" random-host-forest)
         (only-in "private/forest-referee.rkt"
                  bytes->host-forest
                  host-forest->bytes
                  host-forest-trees
                  op-codes)
         (only-in "private/python-env.rkt"
                  floats->bits
                  python-sklearn-version
                  test-twin
                  twin-results))

(define-runtime-path twin "python/forest_twin.py")

(define (twin-of cases #:expected-sklearn [sklearn #f])
  (twin-results twin cases #:expected-cuml libcuml-version #:expected-sklearn sklearn))

(define rows 240)
(define features 5)
(define trees 8)

(struct fitted (dtype classes) #:transparent)

(define fits
  (for*/list ([dtype (in-list '(float32 float64))]
              [classes (in-list '(2 3 10 #f))])
    (fitted dtype classes)))

(define (fit-case f)
  (define dtype (fitted-dtype f))
  (define classes (fitted-classes f))
  (random-seed 197)
  (define X
    (for/list ([_ (in-range (* rows features))])
      (/ (random 4096) 256.0)))
  (define y
    (for/list ([i (in-range rows)])
      (modulo (quotient i 3) (or classes 17))))
  (hasheq 'op "fit_bytes"
          'dtype (symbol->string dtype)
          'rows rows
          'trees trees
          'classes (or classes 0)
          'X (floats->bits dtype X)
          'y y))

(define (bytes-in result)
  (base64-decode (string->bytes/latin-1 (hash-ref result 'bytes))))

(test-twin "a forest fitted in Python loads, keeps its bytes and reads the same to the referee"
  (for ([f (in-list fits)]
        [result (in-list (twin-of (map fit-case fits)))])
    (test-case (format "~a" f)
      (define bytes (bytes-in result))
      (define m (bytes->forest-model bytes))
      (check-equal? (forest-model->bytes m) bytes)
      (check-equal? (host-forest->bytes (bytes->host-forest bytes)) bytes)
      (check-equal? (list (forest-model-dtype m)
                          (forest-model-n-trees m)
                          (forest-model-n-features m)
                          (forest-model-n-outputs m))
                    (list (fitted-dtype f)
                          (hash-ref result 'trees)
                          (hash-ref result 'features)
                          (or (fitted-classes f) 1)))
      (native-model-release! m))))

(define estimators '("RandomForestClassifier" "RandomForestRegressor"))

(define (missing-case estimator)
  (random-seed 197)
  (define X
    (for/list ([_ (in-range (* rows features))])
      (if (zero? (random 5))
          +nan.0
          (/ (random 4096) 256.0))))
  (hasheq 'op "fit_missing"
          'estimator estimator
          'rows rows
          'X (floats->bits 'float64 X)
          'y (for/list ([i (in-range rows)])
               (modulo (quotient i 3) 2))))

(define (infinite-split? tree)
  (for/or ([op (in-list (hash-ref tree 'op))]
           [threshold (in-list (hash-ref tree 'threshold))])
    (and (= op (hash-ref op-codes '<=)) (= threshold +inf.0))))

(test-twin "scikit-learn forests that split off missing values at +inf load and keep their bytes"
  (for ([estimator (in-list estimators)]
        [result (in-list (twin-of (map missing-case estimators)
                                  #:expected-sklearn python-sklearn-version))])
    (test-case estimator
      (define bytes (bytes-in result))
      (check-true (ormap infinite-split? (host-forest-trees (bytes->host-forest bytes))))
      (define m (bytes->forest-model bytes))
      (check-equal? (forest-model->bytes m) bytes)
      (native-model-release! m))))

(test-twin "Python's Treelite reads and rewrites our bytes unchanged"
  (define ours
    (for/list ([seed (in-range 32)])
      (define m (bytes->forest-model (host-forest->bytes (random-host-forest seed))))
      (forest-model->bytes m)))
  (define results
    (twin-of (for/list ([bytes (in-list ours)])
               (hasheq 'op "reserialize" 'bytes (bytes->string/latin-1 (base64-encode bytes #""))))))
  (for ([bytes (in-list ours)]
        [result (in-list results)])
    (check-equal? (bytes-in result) bytes)))
