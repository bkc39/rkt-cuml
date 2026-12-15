#lang racket/base

(require (for-syntax racket/base)
         (only-in cuml/svm svr-fit svr-predict svr-result-gamma svr-result-n-iter svr-result-support)
         (only-in cuml/svm/private/native libcuml-version)
         (only-in json json-null)
         (only-in racket/match match-define struct*)
         (only-in racket/math sqr)
         (only-in racket/runtime-path define-runtime-path)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft device-matrix->list* device-vector->list)
         (only-in "common-data.rkt" on-vector worst)
         (only-in "linear-data.rkt" check-law-case law-case on-matrix)
         (only-in "python-env.rkt"
                  floats->bits
                  matrix->bits
                  python-sklearn-version
                  twin-default-params
                  twin-results)
         (only-in "real-mbsgd-data.rkt" diabetes)
         (only-in "svm-data.rkt" svm-fit)
         (only-in "svm-twin-data.rkt" fixture gamma->json scale-ulps-of trial ulps)
         (only-in "svr-data.rkt" dyadic-regression svr-result->svm-fit))

(provide check-svr-cuml-twins
         check-svr-sklearn-twins
         diabetes-fixture
         svr-sklearn-trials
         svr-twin-fixtures
         svr-twin-params)

(define-runtime-path twin "../python/svr_twin.py")

(define twin-epsilon 0.1)

(define (regression n d seed)
  (define-values (rows targets) (dyadic-regression n d seed))
  (fixture (format "regression ~ax~a" n d) rows targets))

(define (standardised ys)
  (define n (length ys))
  (define mean (/ (apply + ys) n))
  (define sd (sqrt (/ (for/sum ([y (in-list ys)]) (sqr (- y mean))) n)))
  (for/list ([y (in-list ys)])
    (/ (- y mean) sd)))

(define (diabetes-fixture)
  (define-values (rows targets) (diabetes #:standardise? #t))
  (fixture "diabetes" rows (standardised targets)))

(define (svr-twin-fixtures)
  (list (regression 300 4 5) (regression 2000 10 6)))

(define (trial-fit t)
  (match-define (struct* trial
                         ([fixture (struct* fixture ([rows rows] [labels ys]))] [dtype dt]
                                                                                [kernel kernel]
                                                                                [gamma gamma]))
    t)
  (svr-fit (on-matrix rows dt)
           (on-vector ys dt)
           #:kernel kernel
           #:gamma gamma
           #:epsilon twin-epsilon))

(define (twin-request op t gamma)
  (match-define (struct* trial
                         ([fixture (struct* fixture ([rows rows] [labels ys]))] [dtype dt]
                                                                                [kernel kernel]))
    t)
  (hasheq 'op op
          'dtype (symbol->string dt)
          'X (matrix->bits dt (device-matrix->list* (on-matrix rows dt)))
          'y (floats->bits dt (device-vector->list (on-vector ys dt)))
          'w (json-null)
          'kernel (symbol->string kernel)
          'gamma (gamma->json gamma)
          'degree 3
          'coef0 0.0
          'C 1.0
          'tol 1e-3
          'epsilon twin-epsilon
          'cache_size 1024.0))

(define (svr-twin-results requests)
  (twin-results twin
                requests
                #:expected-cuml libcuml-version
                #:expected-sklearn python-sklearn-version))

(define (svr-twin-params #:unbound unbound)
  (twin-default-params twin
                       #:unbound unbound
                       #:expected-cuml libcuml-version
                       #:expected-sklearn python-sklearn-version))

(define (requested op trials fits gamma-of)
  (svr-twin-results (for/list ([t (in-list trials)]
                               [r (in-list fits)])
                      (twin-request op t (gamma-of t r)))))

(define (as-given t _r)
  (match-define (struct* trial ([gamma gamma])) t)
  gamma)

(define (resolved _t r)
  (svr-result-gamma r))

(define (svr-result->hash r rows dt)
  (match-define (struct* svm-fit ([sv sv] [dual dual] [b b])) (svr-result->svm-fit r))
  (hasheq 'support (device-vector->list (svr-result-support r))
          'n_iter (svr-result-n-iter r)
          'support_vectors_bits (matrix->bits dt sv)
          'dual_coef_bits (floats->bits dt dual)
          'intercept_bits (floats->bits dt (list b))
          'predict_bits (floats->bits dt (device-vector->list (svr-predict r (on-matrix rows dt))))))

(define compared '(support n_iter support_vectors_bits dual_coef_bits intercept_bits predict_bits))

(define (check-svr-cuml-twins trials)
  (define fits (map trial-fit trials))
  (define answers (requested "cuml-fit" trials fits as-given))
  (define pinned
    (if (ormap (lambda (t) (positive? (scale-ulps-of t))) trials)
        (requested "cuml-fit" trials fits resolved)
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
    (define departs (scale-ulps-of t))
    (test-case (format "~a ~a ~a gamma ~a" name dt kernel gamma)
      (when (eq? gamma 'scale)
        (check-equal? (ulps (svr-result-gamma r) theirs) departs "T2"))
      (define ours (svr-result->hash r rows dt))
      (define reference (if (positive? departs) at-ours theirs))
      (for ([key (in-list compared)])
        (check-equal? (hash-ref ours key) (hash-ref reference key) (format "T1 ~a" key))))))

(define (svr-sklearn-trials fx dt)
  (for/list ([kernel (in-list '(linear poly rbf))])
    (trial fx dt kernel 'scale)))

(define sklearn-bounds (hasheq 'linear 0.011 'poly 0.022 'rbf 0.0025))

(define tube-tol 5e-3)

(define (on-tube? y p)
  (<= (abs (- (abs (- y p)) twin-epsilon)) tube-tol))

(define (tube-only? ours theirs ys ps qs)
  (for/and ([y (in-list ys)]
            [p (in-list ps)]
            [q (in-list qs)]
            [i (in-naturals)]
            #:unless (eq? (and (memv i ours) #t) (and (memv i theirs) #t)))
    (and (on-tube? y p) (on-tube? y q))))

(define (check-svr-sklearn-twins trials)
  (define fits (map trial-fit trials))
  (define answers (requested "sklearn-fit" trials fits resolved))
  (for ([t (in-list trials)]
        [r (in-list fits)]
        [theirs (in-list answers)])
    (match-define (struct* trial
                           ([fixture (struct* fixture ([name name] [rows rows] [labels ys]))]
                            [dtype dt]
                            [kernel kernel]))
      t)
    (test-case (format "~a ~a ~a" name dt kernel)
      (define ours (device-vector->list (svr-predict r (on-matrix rows dt))))
      (define their-predictions (hash-ref theirs 'predict))
      (define y (device-vector->list (on-vector ys dt)))
      (check-law-case "S1" (worst ours their-predictions) (hash-ref sklearn-bounds kernel))
      (law-case "S2"
        (check-true (tube-only? (device-vector->list (svr-result-support r))
                                (hash-ref theirs 'support)
                                y
                                ours
                                their-predictions))))))
