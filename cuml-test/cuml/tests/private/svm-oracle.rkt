#lang racket/base

(require (for-syntax racket/base
                     syntax/parse/pre)
         (only-in cuml/svm/private/kernel precomputed?)
         (only-in math/bigfloat bf bf-precision bfexp bftanh bigfloat->rational)
         (only-in racket/flonum flsingle)
         (only-in racket/list append* count first make-list)
         (only-in racket/match match match-define struct*)
         (only-in rackunit check-equal? check-pred check-true test-case)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in threading ~>)
         (only-in "common-data.rkt" gamma unit-roundoff)
         (only-in "exact-algebra.rkt" dot)
         (only-in "linear-data.rkt" check-law-case dtypes law-case on-matrix)
         (only-in "svm-data.rkt"
                  case-fit
                  decisions
                  fit-tol
                  fresh-rows
                  gram-source-kernel
                  gram-source-points
                  gram-rows
                  kernels
                  result->svm-fit
                  svm-case
                  svm-case-dtype
                  svm-case-kernel
                  svm-case-name
                  svm-case-source
                  svm-fit
                  svm-fit-classes
                  svr-case-epsilon
                  svr-case?
                  weighted-cases))

(provide (struct-out kkt)
         balance-bound
         cases-of
         check-cases
         check-kkt
         check-referee
         check-weighted-kkt
         decision-bound
         decision-ratio
         exact
         exact-decision
         exact-kernel
         exact-rows
         fit-kernel
         kkt-bounds
         kkt-of
         narrow
         narrowed
         penalties
         penalties-of
         referee-rows
         rounded
         rounded-rows
         signed-labels
         spread-duals
         stepped
         test-gpu-part)

(struct kkt
        (duals-nonnegative box-excess
                           balance
                           gap
                           violation
                           zero-weight-alpha
                           support-exact
                           rows-exact
                           counts)
  #:transparent)

(define (exact v)
  (inexact->exact v))

(define (abs-dot a b)
  (for/sum ([x (in-list a)] [y (in-list b)]) (abs (* x y))))

(define (transcendental f q)
  (parameterize ([bf-precision 192])
    (bigfloat->rational (f (bf q)))))

(define (exact-kernel kernel g degree coef0)
  (define γ (exact g))
  (define c₀ (exact coef0))
  (match kernel
    ['linear dot]
    ['poly (lambda (a b) (expt (+ (* γ (dot a b)) c₀) degree))]
    ['rbf
     (lambda (a b)
       (transcendental bfexp (- (* γ (for/sum ([x (in-list a)] [y (in-list b)]) (expt (- x y) 2))))))]
    ['sigmoid (lambda (a b) (transcendental bftanh (+ (* γ (dot a b)) c₀)))]))

(define (fit-kernel fit)
  (match-define (struct* svm-fit ([kernel kernel] [gamma g] [degree degree] [coef0 coef0])) fit)
  (exact-kernel kernel g degree coef0))

(define (exact-rows rows)
  (for/list ([row (in-list rows)])
    (map exact row)))

(define (signed-labels classes y)
  (match-define (list _ positive) classes)
  (for/list ([v (in-list y)])
    (if (equal? v positive) 1 -1)))

(define (narrow dt v)
  (define single (if (eq? dt 'float32) flsingle values))
  (~> v real->double-flonum single))

(define (narrowed dt vs)
  (map (lambda (v) (narrow dt v)) vs))

(define (rounded dt v)
  (exact (narrow dt v)))

(define (rounded-rows dt rows)
  (for/list ([row (in-list rows)])
    (map (lambda (v) (rounded dt v)) row)))

(define (stepped dt v k)
  (define size (if (eq? dt 'float32) 4 8))
  (define bits (integer-bytes->integer (real->floating-point-bytes v size) #t))
  (floating-point-bytes->real (integer->integer-bytes (+ bits k) size #t)))

(define (penalties-of C w n dt)
  (define CT (rounded dt C))
  (for/list ([wi (in-list (or w (make-list n 1)))])
    (rounded dt (* CT wi))))

(define (penalties c)
  (match-define (struct* svm-case ([C C] [w w] [y y] [dtype dt])) c)
  (penalties-of C w (length y) dt))

(define (kkt-bounds dt tol)
  (if (eq? dt 'float32)
      (values (+ 1 (expt 2 -23)) (* 2 (exact tol)))
      (values 1 (* (exact tol) (+ 1 (expt 2 -20))))))

(define (spread-duals n support dual)
  (define full (make-vector n 0))
  (for ([i (in-list support)]
        [v (in-list dual)])
    (vector-set! full i (exact v)))
  full)

(define (balance-bound dt n-iter Cs dual total)
  (define u (exact (unit-roundoff dt)))
  (+ (* 2 u n-iter (apply max Cs)) (* (gamma (length dual) u) total)))

(struct variable (sign alpha C f))

(define (variables c fit gs duals Cs)
  (match-define (struct* svm-case ([y y₀] [dtype dt])) c)
  (define ε (and (svr-case? c) (rounded dt (svr-case-epsilon c))))
  (if (svr-case? c)
      (append* (for/list ([g (in-list gs)]
                          [v (in-list y₀)]
                          [C (in-list Cs)]
                          [d (in-vector duals)])
                 (define f (- g (rounded dt v)))
                 (list (variable 1 (max d 0) C (+ f ε)) (variable -1 (max (- d) 0) C (- f ε)))))
      (for/list ([g (in-list gs)]
                 [y (in-list (signed-labels (svm-fit-classes fit) y₀))]
                 [C (in-list Cs)]
                 [d (in-vector duals)])
        (variable y (* y d) C (- g y)))))

(define (support-counts c dual)
  (if (svr-case? c)
      (list (count (lambda (d) (not (zero? d))) dual))
      (list (count negative? dual) (count positive? dual))))

(define (in-up? v)
  (match-define (variable y a C _) v)
  (or (and (> y 0) (< a C)) (and (< y 0) (> a 0))))

(define (in-low? v)
  (match-define (variable y a C _) v)
  (or (and (< y 0) (< a C)) (and (> y 0) (> a 0))))

(define (gram-sums G support dual)
  (for/list ([row (in-list G)])
    (define at (list->vector row))
    (for/sum ([s (in-list support)] [d (in-list dual)]) (* d (vector-ref at s)))))

(define (kernel-sums X sv dual k)
  (for/list ([x (in-list X)])
    (for/sum ([s (in-list sv)] [d (in-list dual)]) (* d (k s x)))))

(define (kkt-of c fit)
  (match-define (struct* svm-case ([X X₀] [dtype dt] [source source])) c)
  (match-define (struct* svm-fit
                         ([sv sv₀] [support support]
                                   [dual dual₀]
                                   [b b₀]
                                   [n-support n-support]
                                   [n-iter n-iter]))
    fit)
  (define X (exact-rows X₀))
  (define sv (and sv₀ (exact-rows sv₀)))
  (define dual (map exact dual₀))
  (define b (exact b₀))
  (define Cs (penalties c))
  (define duals (spread-duals (length X) support dual))
  (define gs
    (if source
        (gram-sums (rounded-rows dt X₀) support dual)
        (kernel-sums X sv dual (fit-kernel fit))))
  (define vs (variables c fit gs duals Cs))
  (define (over pred)
    (for/list ([v (in-list vs)]
               #:when (pred v))
      (variable-f v)))
  (define highest-low (apply max (over in-low?)))
  (define lowest-up (apply min (over in-up?)))
  (define total (for/sum ([d (in-list dual)]) (abs d)))
  (define rows (list->vector X₀))
  (define duals-nonnegative
    (for/and ([v (in-list vs)])
      (>= (variable-alpha v) 0)))
  (define box-excess
    (for/fold ([worst 0])
              ([v (in-list vs)]
               #:when (positive? (variable-C v)))
      (max worst (/ (variable-alpha v) (variable-C v)))))
  (define zero-weight-alpha
    (for/sum ([v (in-list vs)] #:when (zero? (variable-C v))) (abs (variable-alpha v))))
  (define lengths-agree (= (length support) (length dual) (apply + n-support)))
  (define support-exact
    (and lengths-agree (andmap (lambda (d) (not (zero? d))) dual) (apply < support)))
  (define rows-exact
    (if source
        (not sv)
        (and lengths-agree
             (= (length sv) (length support))
             (for/and ([s (in-list sv)]
                       [i (in-list support)])
               (equal? s (map (lambda (v) (rounded dt v)) (vector-ref rows i)))))))
  (define counts (equal? n-support (support-counts c dual)))
  (define balance (/ (abs (apply + dual)) (balance-bound dt n-iter Cs dual total)))
  (define gap (- highest-low lowest-up))
  (define violation (max (+ highest-low b) (- (- b) lowest-up)))
  (kkt duals-nonnegative
       box-excess
       balance
       gap
       violation
       zero-weight-alpha
       support-exact
       rows-exact
       counts))

(define (kernel-terms fit x)
  (match-define (struct* svm-fit ([sv sv] [support support] [kernel kernel])) fit)
  (define ex (map exact x))
  (cond
    [(precomputed? kernel)
     (define row (list->vector ex))
     (for/list ([s (in-list support)])
       (vector-ref row s))]
    [else
     (define k (fit-kernel fit))
     (for/list ([s (in-list sv)])
       (k (map exact s) ex))]))

(define (exact-decision fit x)
  (match-define (struct* svm-fit ([dual dual] [b b])) fit)
  (+ (for/sum ([v (in-list (kernel-terms fit x))] [d (in-list dual)]) (* (exact d) v)) (exact b)))

(define (kernel-error fit u s x)
  (match-define (struct* svm-fit ([kernel kernel] [gamma g] [degree degree] [coef0 coef0])) fit)
  (define γ (exact g))
  (define c₀ (abs (exact coef0)))
  (define d (length x))
  (define sx (abs-dot s x))
  (define eₐ (+ (* γ (gamma (+ d 1) u) sx) (* u c₀)))
  (match kernel
    ['linear (* (gamma d u) sx)]
    ['poly
     (define a (abs (+ (* γ (dot s x)) (exact coef0))))
     (+ (* degree (expt (+ a eₐ) (max 0 (- degree 1))) eₐ) (* 4 u (expt a degree)))]
    ['rbf
     (define eᵣ (* γ (gamma (+ d 3) u) (+ (dot x x) (dot s s) (* 2 sx))))
     (define k ((fit-kernel fit) s x))
     (* k (+ eᵣ (* eᵣ eᵣ) (* 4 u)))]
    ['sigmoid (+ eₐ (* 4 u))]))

(define (kernel-errors fit u x)
  (match-define (struct* svm-fit ([sv sv] [dual dual] [kernel kernel])) fit)
  (define ex (map exact x))
  (if (precomputed? kernel)
      0
      (for/sum ([s (in-list sv)] [d (in-list dual)])
               (* (abs (exact d)) (kernel-error fit u (map exact s) ex)))))

(define (decision-bound fit dt x)
  (match-define (struct* svm-fit ([dual dual] [b b])) fit)
  (define u (exact (unit-roundoff dt)))
  (+ (kernel-errors fit u x)
     (* (gamma (+ (length dual) 1) u)
        (+ (for/sum ([v (in-list (kernel-terms fit x))] [d (in-list dual)]) (abs (* (exact d) v)))
           (abs (exact b))))))

(define (decision-ratio fit dt rows decisions)
  (for/fold ([worst 0])
            ([x (in-list rows)]
             [d (in-list decisions)])
    (define gap (abs (- (exact d) (exact-decision fit x))))
    (define bound (decision-bound fit dt x))
    (max worst
         (cond
           [(positive? bound) (/ gap bound)]
           [(zero? gap) 0]
           [else +inf.0]))))

(define current-part (make-parameter #f))

(define-syntax-parse-rule (test-gpu-part title:expr
                                         #:part i:exact-positive-integer
                                         #:of k:exact-positive-integer
                                         body:expr ...+)
  #:fail-unless (<= (syntax-e #'i) (syntax-e #'k)) "expected #:part at most #:of"
  (test-gpu (format "~a, part ~a of ~a" title i k)
    (parameterize ([current-part (cons (- i 1) k)])
      body ...)))

(define (in-part cases)
  (match (current-part)
    [#f cases]
    [(cons i k)
     (for/list ([c (in-list cases)]
                [j (in-naturals)]
                #:when (= (modulo j k) i))
       c)]))

(define (cases-of cases
                  #:dtypes [chosen-dtypes dtypes]
                  #:kernels [chosen-kernels (cons 'precomputed kernels)]
                  #:epsilon [epsilon #f]
                  #:sources [sources #f])
  (for/list ([c (in-list cases)]
             #:when (memq (svm-case-dtype c) chosen-dtypes)
             #:when (memq (svm-case-kernel c) chosen-kernels)
             #:when (or (not sources) (memq (gram-source-kernel (svm-case-source c)) sources))
             #:when (or (not epsilon) (and (svr-case? c) (eqv? (svr-case-epsilon c) epsilon))))
    c))

(define (check-cases cases check)
  (define chosen (in-part cases))
  (check-pred pair? chosen "the selection has no case")
  (for ([c (in-list chosen)])
    (test-case (svm-case-name c)
      (check c))))

(define fresh 200)

(define (referee-rows c)
  (match-define (struct* svm-case ([X X] [dtype dt] [source source])) c)
  (cond
    [source
     (define points (gram-source-points source))
     (rounded-rows dt (gram-rows source (fresh-rows fresh (length (first points)) (length X))))]
    [else (fresh-rows fresh (length (first X)) (length X))]))

(define (referee c)
  (match-define (struct* svm-case ([dtype dt])) c)
  (define r (case-fit c))
  (define rows (referee-rows c))
  (check-law-case "R1"
                  (decision-ratio (result->svm-fit r) dt rows (decisions r (on-matrix rows dt)))
                  1))

(define (check-referee cases chosen-kernels #:dtypes [chosen-dtypes dtypes])
  (check-cases (cases-of cases #:dtypes chosen-dtypes #:kernels chosen-kernels) referee))

(define (check-kkt c [fit (result->svm-fit (case-fit c))])
  (match-define (struct* svm-case ([dtype dt])) c)
  (define-values (box gap-bound) (kkt-bounds dt fit-tol))
  (match-define (struct* kkt
                         ([duals-nonnegative nonnegative] [box-excess excess]
                                                          [balance ratio]
                                                          [gap gap]
                                                          [violation violation]
                                                          [zero-weight-alpha zero-alpha]
                                                          [support-exact support]
                                                          [rows-exact rows]
                                                          [counts counts]))
    (kkt-of c fit))
  (unless (svr-case? c)
    (law-case "K1 duals nonnegative"
      (check-true nonnegative)))
  (check-law-case "K1 box" excess box)
  (check-law-case "K2" ratio 1)
  (check-law-case "K3" gap gap-bound)
  (check-law-case "K4" violation gap-bound)
  (law-case "K5"
    (check-equal? zero-alpha 0))
  (law-case "K6"
    (check-true support)
    (check-true counts))
  (law-case "K7"
    (check-true rows)))

(define (check-weighted-kkt dt)
  (check-cases (cases-of (weighted-cases) #:dtypes (list dt)) check-kkt))
