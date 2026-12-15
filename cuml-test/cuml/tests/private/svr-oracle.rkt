#lang racket/base

(require (only-in racket/match match-define struct*)
         (only-in rackunit check-equal? check-true)
         (only-in "linear-data.rkt" check-law-case law-case)
         (only-in "svm-data.rkt"
                  case-fit
                  result->svm-fit
                  svm-case
                  svm-case-dtype
                  svm-fit
                  svr-kkt-cases
                  svr-weighted-cases)
         (only-in "svm-oracle.rkt"
                  balance-bound
                  cases-of
                  check-cases
                  exact
                  exact-rows
                  fit-kernel
                  kkt-bounds
                  narrow
                  penalties-of
                  rounded
                  spread-duals
                  stepped))

(provide (struct-out svr-kkt)
         check-svr-kkt
         check-svr-law
         check-svr-weighted-kkt
         initial-gap
         span-epsilon
         svr-kkt-of)

(struct svr-kkt (box-excess balance gap violation zero-weight-dual support-exact rows-exact)
  #:transparent)

(struct side (α α* C f⁺ f⁻))

(define (svr-kkt-of c fit)
  (match-define (struct* svm-case ([X X₀] [y y₀] [w w] [C C] [epsilon ε] [dtype dt])) c)
  (match-define (struct* svm-fit
                         ([sv sv₀] [support support]
                                   [dual dual₀]
                                   [b b₀]
                                   [n-support n-support]
                                   [n-iter n-iter]))
    fit)
  (define X (exact-rows X₀))
  (define sv (exact-rows sv₀))
  (define dual (map exact dual₀))
  (define b (exact b₀))
  (define ys
    (for/list ([v (in-list y₀)])
      (rounded dt v)))
  (define εT (rounded dt ε))
  (define n (length X))
  (define Cs (penalties-of C w n dt))
  (define k (fit-kernel fit))
  (define duals (spread-duals n support dual))
  (define gs
    (for/list ([x (in-list X)])
      (for/sum ([s (in-list sv)] [d (in-list dual)]) (* d (k s x)))))
  (define sides
    (for/list ([g (in-list gs)]
               [y (in-list ys)]
               [Ci (in-list Cs)]
               [d (in-vector duals)])
      (side (max d 0) (max (- d) 0) Ci (+ (- g y) εT) (- (- g y) εT))))
  (define ups
    (append (for/list ([s (in-list sides)]
                       #:when (< (side-α s) (side-C s)))
              (side-f⁺ s))
            (for/list ([s (in-list sides)]
                       #:when (positive? (side-α* s)))
              (side-f⁻ s))))
  (define lows
    (append (for/list ([s (in-list sides)]
                       #:when (< (side-α* s) (side-C s)))
              (side-f⁻ s))
            (for/list ([s (in-list sides)]
                       #:when (positive? (side-α s)))
              (side-f⁺ s))))
  (define highest-low (apply max lows))
  (define lowest-up (apply min ups))
  (define total (for/sum ([d (in-list dual)]) (abs d)))
  (define rows (list->vector X₀))
  (define box-excess
    (for/fold ([worst 0])
              ([Ci (in-list Cs)]
               [i (in-naturals)]
               #:when (positive? Ci))
      (max worst (/ (abs (vector-ref duals i)) Ci))))
  (define zero-weight-dual
    (for/sum ([Ci (in-list Cs)] [i (in-naturals)] #:when (zero? Ci)) (abs (vector-ref duals i))))
  (define lengths-agree (= (length sv) (length support) (length dual) n-support))
  (define support-exact
    (and lengths-agree
         (andmap (lambda (d) (not (zero? d))) dual)
         (apply < support)
         (= n-support (for/sum ([d (in-vector duals)]) (if (zero? d) 0 1)))))
  (define rows-exact
    (and lengths-agree
         (for/and ([s (in-list sv)]
                   [i (in-list support)])
           (equal? s (map (lambda (v) (rounded dt v)) (vector-ref rows i))))))
  (svr-kkt box-excess
           (/ (abs (apply + dual)) (balance-bound dt n-iter Cs dual total))
           (- highest-low lowest-up)
           (max (+ highest-low b) (- (- b) lowest-up))
           zero-weight-dual
           support-exact
           rows-exact))

(define kkt-tol 1e-3)

(define (check-svr-kkt c [fit (result->svm-fit (case-fit c))])
  (define-values (box gap-bound) (kkt-bounds (svm-case-dtype c) kkt-tol))
  (match-define (struct* svr-kkt
                         ([box-excess excess] [balance ratio]
                                              [gap gap]
                                              [violation violation]
                                              [zero-weight-dual zero-dual]
                                              [support-exact support]
                                              [rows-exact rows]))
    (svr-kkt-of c fit))
  (check-law-case "K1" excess box)
  (check-law-case "K2" ratio 1)
  (check-law-case "K3" gap gap-bound)
  (check-law-case "K4" violation gap-bound)
  (law-case "K5"
    (check-equal? zero-dual 0))
  (law-case "K6"
    (check-true support))
  (law-case "K7"
    (check-true rows)))

(define (check-svr-law dt epsilon)
  (check-cases (cases-of (svr-kkt-cases) #:dtypes (list dt) #:epsilon epsilon) check-svr-kkt))

(define (check-svr-weighted-kkt dt)
  (check-cases (cases-of (svr-weighted-cases) #:dtypes (list dt)) check-svr-kkt))

(define (initial-gap dt y-min y-max ε)
  (define e (narrow dt ε))
  (narrow dt (- (narrow dt (- (- e) y-min)) (narrow dt (- e y-max)))))

(define (span-epsilon dt ys tol k)
  (stepped dt (narrow dt (/ (- (apply max ys) (apply min ys) (narrow dt tol)) 2)) k))
