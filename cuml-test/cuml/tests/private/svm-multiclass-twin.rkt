#lang racket/base

(require (only-in cuml/svm
                  svc-decision-function
                  svc-fit
                  svc-multiclass-result-estimators
                  svc-predict
                  svc-result-gamma
                  svc-result-intercept
                  svc-result-n-iter
                  svc-result-support)
         (only-in json json-null)
         (only-in racket/hash hash-union)
         (only-in racket/list append* first split-at)
         (only-in racket/match match-define struct*)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft device-matrix->list* device-vector->list)
         (only-in "common-data.rkt" on-vector worst)
         (only-in "linear-data.rkt" check-law-case law-case on-matrix)
         (only-in "python-env.rkt" bits->floats floats->bits matrix->bits)
         (only-in "svm-data.rkt" dyadic-multiclass-blobs shapes)
         (only-in "svm-twin-data.rkt"
                  fixture
                  gamma-bits
                  gram-gamma
                  multiclass-trial
                  multiclass-trial-shape
                  precomputed-trials
                  result->hash
                  scale-gamma
                  svc-twin
                  trial
                  trial-kernel
                  twin-answers
                  twin-fixtures
                  twin-gammas
                  twin-request))

(provide check-class-weight-twins
         check-multiclass-twins
         check-sklearn-multiclass
         multiclass-decision-bounds
         multiclass-fixtures
         multiclass-trials)

(define (multiclass-blobs n d k seed)
  (define-values (rows labels) (dyadic-multiclass-blobs n d k seed))
  (fixture (format "~a-class blobs ~ax~a" k n d) rows labels))

(define (multiclass-fixtures)
  (list (multiclass-blobs 300 4 3 5) (multiclass-blobs 2000 10 10 6)))

(define multiclass-decision-bounds (hasheq 'linear 1.3e-2 'poly 7.4e-3 'rbf 1.6e-3))

(define (multiclass-trials dt kernels)
  (append (for*/list ([fx (in-list (multiclass-fixtures))]
                      [kernel (in-list kernels)]
                      [gamma (in-list twin-gammas)]
                      [shape (in-list shapes)])
            (multiclass-trial fx dt kernel gamma shape))
          (for*/list ([t (in-list (precomputed-trials (first (multiclass-fixtures)) dt))]
                      #:when (memq 'linear kernels)
                      [shape (in-list shapes)])
            (match-define (struct* trial ([fixture fx] [kernel kernel] [gamma gamma])) t)
            (multiclass-trial fx dt kernel gamma shape))))

(define (multiclass-fit t)
  (match-define (and
                 (struct* trial
                          ([fixture (struct* fixture ([rows rows] [labels labels]))] [dtype dt]
                                                                                     [kernel kernel]
                                                                                     [gamma gamma]))
                 (struct* multiclass-trial ([shape shape])))
    t)
  (svc-fit (on-matrix rows dt) labels #:kernel kernel #:gamma gamma #:decision-function-shape shape))

(define (estimators-of m)
  (svc-multiclass-result-estimators m))

(define (our-gammas m)
  (for/list ([e (in-list (estimators-of m))])
    (or (svc-result-gamma e) gram-gamma)))

(define (multiclass-request op t m)
  (match-define (and (struct* trial ([fixture (struct* fixture ([labels labels]))] [gamma gamma]))
                     (struct* multiclass-trial ([shape shape])))
    t)
  (twin-request svc-twin
                op
                t
                gamma
                #:settings (hasheq 'shape (symbol->string shape)
                                   'k (add1 (apply max labels))
                                   'gammas (our-gammas m))))

(define (multiclass-outputs m t)
  (match-define (and (struct* trial ([fixture (struct* fixture ([rows rows]))] [dtype dt]))
                     (struct* multiclass-trial ([shape shape])))
    t)
  (define X (on-matrix rows dt))
  (define (joined get)
    (append* (map (lambda (e) (device-vector->list (get e))) (estimators-of m))))
  (hasheq 'support (joined svc-result-support)
          'n_iter (map svc-result-n-iter (estimators-of m))
          'predict (svc-predict m X)
          'decision_bits (matrix->bits (if (eq? shape 'ovo) 'float64 dt)
                                       (device-matrix->list* (svc-decision-function m X)))
          'intercept_bits (floats->bits dt (joined svc-result-intercept))))

(define (gammas-depart? m theirs)
  (not (equal? (map gamma-bits (our-gammas m)) (hash-ref theirs 'gammas_bits))))

(define (pairs-only? t)
  (and (eq? (trial-kernel t) 'precomputed) (eq? (multiclass-trial-shape t) 'ovo)))

(define variance-ulps-departures
  (for/hash ([key (in-list '((float32 9) (float32 27)
                             (float64 3) (float64 5) (float64 12) (float64 28)))])
    (match-define (list dt p) key)
    (values (list "10-class blobs 2000x10" dt 'ovo p) 2)))

(define (check-scale-gammas m t theirs)
  (match-define (and (struct* trial
                              ([fixture (struct* fixture ([name name] [rows rows]))] [dtype dt]
                                                                                     [gamma gamma]))
                     (struct* multiclass-trial ([shape shape])))
    t)
  (when (eq? gamma 'scale)
    (define d (length (first rows)))
    (law-case "the scale gamma is each binary fit's own, within 1 ulp of Python's variance, 2 at the measured pairs"
      (for ([ours (in-list (our-gammas m))]
            [theirs-gamma (in-list (hash-ref theirs 'gammas_bits))]
            [variance (in-list (hash-ref theirs 'variances_bits))]
            [p (in-naturals)])
        (define ulps (hash-ref variance-ulps-departures (list name dt shape p) 1))
        (define (at k)
          (scale-gamma d (first (bits->floats dt (list (+ variance k))))))
        (check-equal? theirs-gamma (gamma-bits (at 0)))
        (check-true (for/or ([k (in-range (- ulps) (add1 ulps))])
                      (= ours (at k))))))))

(define (check-multiclass-twins trials)
  (define fits (map multiclass-fit trials))
  (define direct
    (twin-answers
     svc-twin
     (for/list ([t (in-list trials)]
                [m (in-list fits)])
       (multiclass-request (if (pairs-only? t) "cuml-pairs-fit" "cuml-multiclass-fit") t m))))
  (define pinned?
    (for/list ([t (in-list trials)]
               [m (in-list fits)]
               [theirs (in-list direct)])
      (and (not (pairs-only? t)) (gammas-depart? m theirs))))
  (define pinned
    (twin-answers svc-twin
                  (for/list ([t (in-list trials)]
                             [m (in-list fits)]
                             [p? (in-list pinned?)]
                             #:when p?)
                    (multiclass-request "cuml-pairs-fit" t m))))
  (for/fold ([pinned pinned])
            ([t (in-list trials)]
             [m (in-list fits)]
             [theirs (in-list direct)]
             [p? (in-list pinned?)])
    (match-define (and (struct* trial
                                ([fixture (struct* fixture ([name name]))] [dtype dt]
                                                                           [kernel kernel]
                                                                           [gamma gamma]))
                       (struct* multiclass-trial ([shape shape])))
      t)
    (define reference
      (if p?
          (car pinned)
          theirs))
    (test-case (format "~a ~a ~a gamma ~a ~a" name dt kernel gamma shape)
      (unless (pairs-only? t)
        (check-scale-gammas m t theirs))
      (law-case "multiclass fits are Python cuML's, bit for bit"
        (for ([(key v) (in-hash (multiclass-outputs m t))])
          (check-equal? v (hash-ref reference key) (format "~a" key)))))
    (if p?
        (cdr pinned)
        pinned)))

(define (labels-agreement ours theirs)
  (/ (for/sum ([a (in-list ours)] [b (in-list theirs)]) (if (equal? a b) 1 0)) (length ours)))

(define (votes-agree? a b)
  (equal? (map round a) (map round b)))

(define (worst-decision ours theirs)
  (for/fold ([w 0.0])
            ([a (in-list ours)]
             [b (in-list theirs)]
             #:when (votes-agree? a b))
    (max w (worst a b))))

(define (class-weight->json cw)
  (if (hash? cw)
      (for/list ([(label v) (in-hash cw)])
        (list label v))
      (symbol->string cw)))

(define (check-sklearn-multiclass kernel #:bounds bounds #:class-weights class-weights #:least least)
  (for* ([fx (in-list (multiclass-fixtures))]
         [cw (in-list class-weights)])
    (match-define (struct* fixture ([name name] [rows rows] [labels labels])) fx)
    (define-values (train test) (split-at rows (quotient (* 3 (length rows)) 4)))
    (define-values (train-labels _test-labels) (split-at labels (length train)))
    (define t (trial (fixture name train train-labels) 'float64 kernel 'scale))
    (define settings
      (hash-union (hasheq 'test (matrix->bits 'float64 test))
                  (if cw
                      (hasheq 'class_weight (class-weight->json cw))
                      (hasheq))))
    (match-define (list theirs)
      (twin-answers
       svc-twin
       (list (twin-request svc-twin "sklearn-multiclass-fit" t 'scale #:settings settings))))
    (define X (on-matrix train 'float64))
    (define probe (on-matrix test 'float64))
    (test-case (format "~a ~a class-weight ~a" name kernel cw)
      (for ([gamma (in-list (list 'scale (hash-ref theirs 'gamma)))])
        (define m (svc-fit X train-labels #:kernel kernel #:gamma gamma #:class-weight cw))
        (define agreement (labels-agreement (svc-predict m probe) (hash-ref theirs 'predict)))
        (law-case "labels agree with scikit-learn's SVC"
          (check-true (>= agreement
                          (if (symbol? gamma)
                              (car least)
                              (cdr least)))
                      (format "agreement ~a at gamma ~a" (exact->inexact agreement) gamma)))
        (unless (symbol? gamma)
          (check-law-case "near scikit-learn's decision where the votes agree"
                          (worst-decision (device-matrix->list* (svc-decision-function m probe))
                                          (hash-ref theirs 'decision))
                          (hash-ref bounds kernel)))))))

(define (check-class-weight-twins dt)
  (define fx (first (twin-fixtures)))
  (match-define (struct* fixture ([rows rows] [labels labels])) fx)
  (define w
    (for/list ([i (in-range (length labels))])
      (if (even? i) 1.0 2.0)))
  (define X (on-matrix rows dt))
  (define grid
    (for*/list ([kernel (in-list '(linear rbf))]
                [cw (in-list (list (hash 0 0.5 1 3.0) (hash 1 1.75) 'balanced))]
                [weighted? (in-list '(#f #t))])
      (list kernel cw weighted?)))
  (define answers
    (twin-answers svc-twin
                  (for/list ([row (in-list grid)])
                    (match-define (list kernel cw weighted?) row)
                    (twin-request svc-twin
                                  "cuml-fit"
                                  (trial fx dt kernel 'auto)
                                  'auto
                                  #:settings (hasheq 'class_weight (class-weight->json cw)
                                                     'w (if weighted?
                                                            (floats->bits dt w)
                                                            (json-null)))))))
  (for ([row (in-list grid)]
        [theirs (in-list answers)])
    (match-define (list kernel cw weighted?) row)
    (test-case (format "~a ~a ~a weighted ~a" dt kernel cw weighted?)
      (define r
        (svc-fit X
                 labels
                 #:kernel kernel
                 #:gamma 'auto
                 #:class-weight cw
                 #:sample-weight (and weighted? (on-vector w dt))))
      (law-case "binary class-weighted fits are Python cuML's, bit for bit"
        (for ([(key v) (in-hash (result->hash svc-twin r rows dt))])
          (check-equal? v (hash-ref theirs key) (format "~a" key)))))))
