#lang racket/base

(require (only-in cuml/svm
                  svc-fit
                  svc-result-gamma
                  svc-result-n-features-in
                  svc-result-support-vectors
                  svr-fit
                  svr-result-gamma
                  svr-result-n-features-in
                  svr-result-support-vectors
                  svr-result?)
         (only-in racket/list first take)
         (only-in racket/match match match-define struct*)
         (only-in rackunit check-equal? check-false check-pred check-true test-case)
         (only-in raft device-matrix->list*)
         (only-in "blob-data.rkt" normal-source)
         (only-in "linear-data.rkt" dtypes law-case on-matrix)
         (only-in "linear-refusal-rows.rkt" with-cell)
         (only-in "svm-data.rkt"
                  case-fit
                  check-refused
                  decisions
                  fresh-rows
                  gram-rows
                  gram-source
                  gram-source-points
                  kernels
                  native-case
                  result->svm-fit
                  svm-case
                  svm-case-dtype
                  svm-case-source
                  svm-fit
                  svm-fit-support)
         (only-in "svm-oracle.rkt" check-kkt))

(provide check-determinism
         check-gram-exact
         check-linear-identity
         check-shape-laws
         exact-dot?
         fit-parts
         gram-asymmetric
         gram-noisy
         gram-scaled
         linear-gram)

(define (linear-gram rows)
  (gram-rows (gram-source rows 'linear 1 3 0) rows))

(define (gram-asymmetric G)
  (match-define (cons (list* _ g₀₁ _) _) G)
  (with-cell G 0 1 (+ 1.0 g₀₁)))

(define (gram-scaled G by)
  (map (lambda (row) (map (lambda (g) (* by g)) row)) G))

(define (gram-noisy G seed)
  (define next (normal-source seed))
  (map (lambda (row) (map (lambda (g) (+ g (/ (next) 2))) row)) G))

(struct dyadic (numerators exponent))

(define (->dyadic row)
  (define xs (map inexact->exact row))
  (define e
    (for/fold ([e 0]) ([x (in-list xs)])
      (max e (sub1 (integer-length (denominator x))))))
  (dyadic (map (lambda (x) (* x (expt 2 e))) xs) e))

(define grid-bits 12)

(define float32-bits 24)

(define (dyadic-exact-dot? a b)
  (match-define (dyadic ns ea) a)
  (match-define (dyadic ms eb) b)
  (define shift (- grid-bits ea eb))
  (define grain (arithmetic-shift 1 (max 0 (- shift))))
  (define products (map * ns ms))
  (and (andmap (lambda (p) (zero? (remainder p grain))) products)
       (< (apply + (map abs products)) (arithmetic-shift 1 (- float32-bits shift)))))

(define (exact-dot? a b)
  (dyadic-exact-dot? (->dyadic a) (->dyadic b)))

(define (check-gram-exact c)
  (define source (svm-case-source c))
  (define points (gram-source-points source))
  (define fresh (fresh-rows 200 (length (first points)) (length points)))
  (law-case "G0"
    (define dyadic-points (map ->dyadic points))
    (for ([rows (in-list (list points fresh))])
      (check-true (for*/and ([row (in-list (map ->dyadic rows))]
                             [point (in-list dyadic-points)])
                    (dyadic-exact-dot? row point))))))

(define (fit-parts r)
  (match-define (struct* svm-fit ([support s] [dual d] [b b] [n-support n] [n-iter it]))
    (result->svm-fit r))
  (list s d b n it))

(define (check-linear-identity c)
  (define dt (svm-case-dtype c))
  (define source (svm-case-source c))
  (define points (gram-source-points source))
  (define fresh (fresh-rows 200 (length (first points)) (length points)))
  (define ours (case-fit c))
  (define theirs (case-fit (native-case c)))
  (law-case "G1"
    (check-equal? (fit-parts ours) (fit-parts theirs))
    (check-equal? (decisions ours (on-matrix (gram-rows source fresh) dt))
                  (decisions theirs (on-matrix fresh dt)))))

(define (part svc-get svr-get r)
  ((if (svr-result? r) svr-get svc-get) r))

(define (check-shape-laws c refusal-prefix)
  (define dt (svm-case-dtype c))
  (define source (svm-case-source c))
  (define points (gram-source-points source))
  (define n (length points))
  (define G (on-matrix (gram-rows source points) dt))
  (define before (device-matrix->list* G))
  (define r (case-fit c #:X G))
  (law-case "H1"
    (check-false (part svc-result-support-vectors svr-result-support-vectors r))
    (check-false (part svc-result-gamma svr-result-gamma r)))
  (law-case "H2"
    (check-equal? (part svc-result-n-features-in svr-result-n-features-in r) n))
  (law-case "H3"
    (check-equal? (device-matrix->list* G) before))
  (law-case "H4"
    (define at-rows (decisions r G))
    (check-true (andmap (lambda (v) (and (rational? v) (flonum? v))) at-rows))
    (check-equal? at-rows (decisions (case-fit (native-case c)) (on-matrix points dt))))
  (law-case "H5"
    (for ([columns (in-list (list (- n 1) (+ n 1)))])
      (define rows
        (for/list ([row (in-list (gram-rows source points))])
          (if (< columns n)
              (take row columns)
              (append row '(0.0)))))
      (check-refused (format "~a: X: expected ~a columns, got ~a" refusal-prefix n columns)
                     (lambda () (decisions r (on-matrix rows dt)))))))

(define (check-determinism c)
  (define (fit-at cache)
    (result->svm-fit (case-fit c #:cache-size cache)))
  (define once (fit-at 1024.0))
  (law-case "D1"
    (check-equal? (fit-at 1024.0) once)
    (check-equal? (fit-at 1024.0) once))
  (law-case "D2"
    (check-equal? (fit-at 4096.0) once)
    (check-kkt c (fit-at 1.0))))
