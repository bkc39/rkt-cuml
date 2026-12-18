#lang racket/base

(require (for-syntax racket/base)
         (only-in cuml/svm svc-decision-function svc-fit svc-predict svc-result-support)
         (only-in cuml/svm/private/native libcuml-version)
         (only-in json json-null)
         (only-in racket/flonum ->fl fl* fl/)
         (only-in racket/hash hash-union)
         (only-in racket/list first)
         (only-in racket/match match-define struct*)
         (only-in racket/runtime-path define-runtime-path)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft device-matrix->list* device-vector->list)
         (only-in threading ~>)
         (only-in "common-data.rkt" worst)
         (only-in "linear-data.rkt" check-law-case law-case on-matrix)
         (only-in "logistic-data.rkt" correct lr-case-X lr-case-y)
         (only-in "python-env.rkt"
                  bits->floats
                  floats->bits
                  matrix->bits
                  python-sklearn-version
                  test-twin
                  twin-default-params
                  twin-results)
         (only-in "real-logistic-data.rkt" labelled-case labelled-set)
         (only-in "svm-data.rkt"
                  dyadic-blobs
                  gram-rows
                  gram-source
                  result->svm-fit
                  svm-fit
                  svm-fit-gamma))

(provide (struct-out fixture)
         (struct-out gram-fixture)
         (struct-out multiclass-trial)
         (struct-out trial)
         (struct-out twin)
         breast-cancer
         check-cuml-twins
         check-sklearn-dtype
         check-sklearn-twins
         differs-only-on?
         fitted-trials
         gamma-bits
         gram-gamma
         one-rounding?
         precomputed-trials
         resolved
         result->hash
         scale-gamma
         separable-blobs
         sklearn-bound
         sklearn-trials
         svc-twin
         trial-fit
         twin-answers
         twin-fixtures
         twin-gammas
         twin-params
         twin-request)

(define-runtime-path svc-script "../python/svc_twin.py")

(struct twin (script fit targets settings outputs sklearn-bounds))

(define svc-twin
  (twin svc-script
        (lambda (X labels _dt kernel gamma) (svc-fit X labels #:kernel kernel #:gamma gamma))
        (lambda (labels _dt) labels)
        (hasheq)
        (lambda (r X dt)
          (hasheq 'predict (svc-predict r X)
                  'decision_bits (floats->bits dt (device-vector->list (svc-decision-function r X)))))
        (hasheq 'linear 0.04 'poly 0.064 'rbf 0.002)))

(struct fixture (name rows labels))

(struct trial (fixture dtype kernel gamma))

(struct multiclass-trial trial (shape))

(struct gram-fixture fixture (kernel))

(define gram-gamma 0.25)

(define (gram-of fx kernel)
  (match-define (struct* fixture ([name name] [rows rows] [labels labels])) fx)
  (define source (gram-source rows kernel gram-gamma 3 0))
  (gram-fixture (format "~a ~a gram" name kernel) (gram-rows source rows) labels kernel))

(define (precomputed-trials fx dt)
  (for/list ([kernel (in-list '(linear rbf))])
    (trial (gram-of fx kernel) dt 'precomputed gram-gamma)))

(define (sklearn-bound family t)
  (match-define (struct* trial ([fixture fx] [kernel kernel])) t)
  (hash-ref (twin-sklearn-bounds family)
            (if (gram-fixture? fx)
                (gram-fixture-kernel fx)
                kernel)))

(define (blobs n d seed #:sep [sep 3/2] #:flip [flip 1/20])
  (define-values (rows labels) (dyadic-blobs n d seed #:sep sep #:flip flip))
  (fixture (format "blobs ~ax~a sep ~a" n d sep) rows labels))

(define (separable-blobs)
  (blobs 300 4 8 #:sep 8 #:flip 0))

(define (breast-cancer)
  (define set (labelled-set 'breast-cancer "diagnosis" '("id") #:standardise? #t))
  (fixture "breast cancer" (lr-case-X (labelled-case set)) (lr-case-y (labelled-case set))))

(define (twin-fixtures)
  (list (blobs 300 4 5) (blobs 2000 10 6)))

(define twin-gammas '(0.25 auto scale))

(define (gamma->json gamma)
  (if (symbol? gamma)
      (symbol->string gamma)
      (real->double-flonum gamma)))

(define ((trial-fit family) t)
  (match-define (struct* trial
                         ([fixture (struct* fixture ([rows rows] [labels labels]))] [dtype dt]
                                                                                    [kernel kernel]
                                                                                    [gamma gamma]))
    t)
  ((twin-fit family) (on-matrix rows dt) labels dt kernel gamma))

(define (twin-request family op t gamma #:settings [settings (hasheq)])
  (match-define (struct* trial
                         ([fixture (struct* fixture ([rows rows] [labels labels]))] [dtype dt]
                                                                                    [kernel kernel]))
    t)
  (~> (hasheq 'op op
              'dtype (symbol->string dt)
              'X (matrix->bits dt (device-matrix->list* (on-matrix rows dt)))
              'y ((twin-targets family) labels dt)
              'w (json-null)
              'kernel (symbol->string kernel)
              'gamma (gamma->json gamma)
              'degree 3
              'coef0 0.0
              'C 1.0
              'tol 1e-3
              'cache_size 1024.0)
      (hash-union (twin-settings family) settings #:combine newer)))

(define (newer _old new)
  new)

(define (twin-params family #:unbound unbound)
  (twin-default-params (twin-script family)
                       #:unbound unbound
                       #:expected-cuml libcuml-version
                       #:expected-sklearn python-sklearn-version))

(define (twin-answers family requests)
  (twin-results (twin-script family)
                requests
                #:expected-cuml libcuml-version
                #:expected-sklearn python-sklearn-version))

(define (requested family op trials fits gamma-of)
  (twin-answers family
                (for/list ([t (in-list trials)]
                           [r (in-list fits)])
                  (twin-request family op t (gamma-of t r)))))

(define (fitted-trials family op trials gamma-of)
  (define fits (map (trial-fit family) trials))
  (values fits (requested family op trials fits gamma-of)))

(define (as-given t _r)
  (trial-gamma t))

(define (resolved t r)
  (or (svm-fit-gamma (result->svm-fit r)) (trial-gamma t)))

(define (result->hash family r rows dt)
  (match-define (struct* svm-fit ([sv sv] [support support] [dual dual] [b b] [n-iter n-iter]))
    (result->svm-fit r))
  (hash-union (hasheq 'support support
                      'n_iter n-iter
                      'support_vectors_bits (if sv
                                                (matrix->bits dt sv)
                                                '())
                      'dual_coef_bits (floats->bits dt dual)
                      'intercept_bits (floats->bits dt (list b)))
              ((twin-outputs family) r (on-matrix rows dt) dt)
              #:combine newer))

(define (scale-gamma d variance)
  (fl/ 1.0 (fl* (->fl d) variance)))

(define (their-variance dt theirs [k 0])
  (match-define (list bits) (hash-ref theirs 'variance_bits))
  (match-define (list variance) (bits->floats dt (list (+ bits k))))
  variance)

(define (one-rounding? dt d gamma theirs)
  (for/or ([k (in-list '(-1 0 1))])
    (= gamma (scale-gamma d (their-variance dt theirs k)))))

(define (their-scale-gamma? dt d theirs)
  (= (first (hash-ref theirs 'gamma64_bits)) (gamma-bits (scale-gamma d (their-variance dt theirs)))))

(define (gamma-bits gamma)
  (first (floats->bits 'float64 (list gamma))))

(define (departs? t r theirs)
  (and (eq? (trial-gamma t) 'scale)
       (not (= (gamma-bits (svm-fit-gamma (result->svm-fit r)))
               (first (hash-ref theirs 'gamma64_bits))))))

(define (check-cuml-twins family trials)
  (define-values (fits answers) (fitted-trials family "cuml-fit" trials as-given))
  (define pinned
    (if (for/or ([t (in-list trials)]
                 [r (in-list fits)]
                 [theirs (in-list answers)])
          (departs? t r theirs))
        (requested family "cuml-fit" trials fits resolved)
        answers))
  (for ([t (in-list trials)]
        [r (in-list fits)]
        [theirs (in-list answers)]
        [at-ours (in-list pinned)])
    (match-define (struct* trial
                           ([fixture (struct* fixture ([name name] [rows rows]))] [dtype dt]
                                                                                  [kernel kernel]
                                                                                  [gamma gamma]))
      t)
    (test-case (format "~a ~a ~a gamma ~a" name dt kernel gamma)
      (when (eq? gamma 'scale)
        (define d (length (first rows)))
        (law-case "T2"
          (check-true (their-scale-gamma? dt d theirs))
          (check-true (one-rounding? dt d (svm-fit-gamma (result->svm-fit r)) theirs))))
      (define ours (result->hash family r rows dt))
      (define reference (if (departs? t r theirs) at-ours theirs))
      (for ([(key v) (in-hash ours)])
        (check-equal? v (hash-ref reference key) (format "T1 ~a" key))))))

(define sklearn-kernels '(linear poly rbf))

(define (sklearn-trials fx dt)
  (for/list ([kernel (in-list sklearn-kernels)])
    (trial fx dt kernel 'scale)))

(define sklearn-margin 0.05)

(define (check-sklearn-twins trials #:separable? [separable? #f])
  (define-values (fits answers) (fitted-trials svc-twin "sklearn-fit" trials resolved))
  (for ([t (in-list trials)]
        [r (in-list fits)]
        [theirs (in-list answers)])
    (match-define (struct* trial
                           ([fixture (struct* fixture ([name name] [rows rows] [labels truth]))]
                            [dtype dt]
                            [kernel kernel]))
      t)
    (test-case (format "~a ~a ~a" name dt kernel)
      (define X (on-matrix rows dt))
      (define ours (device-vector->list (svc-decision-function r X)))
      (define labels (svc-predict r X))
      (define their-decisions (hash-ref theirs 'decision))
      (define their-labels (hash-ref theirs 'predict))
      (cond
        [separable?
         (law-case "S3"
           (check-equal? labels their-labels)
           (check-true (differs-only-on? (lambda (d e) (and (on-margin? d) (on-margin? e)))
                                         (device-vector->list (svc-result-support r))
                                         (hash-ref theirs 'support)
                                         ours
                                         their-decisions)))]
        [else
         (check-law-case "S1" (worst ours their-decisions) (sklearn-bound svc-twin t))
         (law-case "S2"
           (for ([l (in-list labels)]
                 [l-sk (in-list their-labels)]
                 [d (in-list their-decisions)]
                 #:when (> (abs d) sklearn-margin))
             (check-equal? l l-sk)))
         (check-equal? (correct labels truth) (correct their-labels truth) "train accuracy")]))))

(define margin-tol 2e-3)

(define (on-margin? d)
  (<= (abs (- (abs d) 1.0)) margin-tol))

(define (differs-only-on? on? ours theirs . columns)
  (for/and ([row (in-list (apply map list columns))]
            [i (in-naturals)]
            #:unless (eq? (and (memv i ours) #t) (and (memv i theirs) #t)))
    (apply on? row)))

(define (check-sklearn-dtype dt)
  (test-twin (format
              "standardised breast-cancer ~a decisions are near sklearn's, labels equal off the boundary"
              dt)
    (check-sklearn-twins (sklearn-trials (breast-cancer) dt)))
  (test-twin (format
              "separable ~a blobs give sklearn's labels; the support sets differ only on the margin"
              dt)
    (check-sklearn-twins (sklearn-trials (separable-blobs) dt) #:separable? #t)))

