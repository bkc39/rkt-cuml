#lang racket/base

(require (only-in cuml/svm svr-predict)
         (only-in racket/list first)
         (only-in racket/match match-define struct*)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft device-vector->list)
         (only-in "linear-data.rkt" check-law-case law-case on-matrix)
         (only-in "svm-data.rkt" fresh-rows svm-fit)
         (only-in "svm-oracle.rkt"
                  balance-bound
                  decision-ratio
                  exact
                  exact-rows
                  fit-kernel
                  kkt-bounds
                  penalties-of
                  rounded)
         (only-in "svr-data.rkt"
                  case-fit
                  svr-case
                  svr-case-dtype
                  svr-case-epsilon
                  svr-case-kernel
                  svr-case-name
                  svr-kkt-cases
                  svr-result->svm-fit
                  svr-weighted-cases))

(provide (struct-out svr-kkt)
         check-svr-kkt
         check-svr-law
         check-svr-referee
         check-svr-weighted-kkt
         svr-kkt-of)

(struct svr-kkt (box-excess balance gap violation zero-weight-dual support-exact rows-exact)
  #:transparent)

(define (spread-duals n support dual)
  (define full (make-vector n 0))
  (for ([i (in-list support)]
        [v (in-list dual)])
    (vector-set! full i v))
  full)

(define (svr-kkt-of c fit)
  (match-define (struct* svr-case ([X X₀] [y y₀] [w w] [C C] [epsilon ε] [dtype dt])) c)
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
  (define-values (ups lows)
    (for/fold ([ups '()]
               [lows '()])
              ([g (in-list gs)]
               [y (in-list ys)]
               [Ci (in-list Cs)]
               [i (in-naturals)])
      (define d (vector-ref duals i))
      (define α (max d 0))
      (define α* (max (- d) 0))
      (define f⁺ (+ (- g y) εT))
      (define f⁻ (- (- g y) εT))
      (values (append (if (< α Ci)
                          (list f⁺)
                          '())
                      (if (> α* 0)
                          (list f⁻)
                          '())
                      ups)
              (append (if (< α* Ci)
                          (list f⁻)
                          '())
                      (if (> α 0)
                          (list f⁺)
                          '())
                      lows))))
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

(define (check-svr-kkt c [fit (svr-result->svm-fit (case-fit c))])
  (define-values (box gap-bound) (kkt-bounds (svr-case-dtype c) kkt-tol))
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

(define (in-part cases part)
  (for/list ([c (in-list cases)]
             [i (in-naturals)]
             #:when (or (not part) (= (modulo i (car part)) (cdr part))))
    c))

(define (check-svr-law dt epsilon #:part [part #f])
  (define chosen
    (for/list ([c (in-list (svr-kkt-cases))]
               #:when (eq? (svr-case-dtype c) dt)
               #:when (= (svr-case-epsilon c) epsilon))
      c))
  (for ([c (in-list (in-part chosen part))])
    (test-case (svr-case-name c)
      (check-svr-kkt c))))

(define (check-svr-weighted-kkt dt #:part [part #f])
  (define chosen
    (for/list ([c (in-list (svr-weighted-cases))]
               #:when (eq? (svr-case-dtype c) dt))
      c))
  (for ([c (in-list (in-part chosen part))])
    (test-case (svr-case-name c)
      (check-svr-kkt c))))

(define fresh 200)

(define (check-svr-referee kernels #:dtypes [dtypes '(float32 float64)] #:part [part #f])
  (define chosen
    (for/list ([c (in-list (svr-kkt-cases))]
               #:when (memq (svr-case-kernel c) kernels)
               #:when (memq (svr-case-dtype c) dtypes))
      c))
  (for ([c (in-list (in-part chosen part))])
    (match-define (struct* svr-case ([X X] [dtype dt])) c)
    (test-case (svr-case-name c)
      (define r (case-fit c))
      (define rows (fresh-rows fresh (length (first X)) (length X)))
      (define predictions (device-vector->list (svr-predict r (on-matrix rows dt))))
      (check-law-case "R1" (decision-ratio (svr-result->svm-fit r) dt rows predictions) 1))))
