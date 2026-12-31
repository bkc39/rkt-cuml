#lang racket/base

(require (only-in racket/list drop list-set make-list)
         (only-in racket/match match-define)
         (only-in rackunit check-not-exn test-case)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/random-forest-refusals.rkt" rows)
         (only-in "private/random-forest-regressor-refusals.rkt" check-refusals fit-of))

(define up-to-3
  (for/list ([i (in-range rows)])
    (+ 1.0 (/ i 20.0))))

(define (each f)
  (map f up-to-3))

(define (times factor)
  (each (lambda (y) (* factor y))))

(define (about mean)
  (each (lambda (y) (+ mean y))))

(define (with-at-9 value [others up-to-3])
  (list-set others 9 value))

(define zeros (make-list rows 0.0))
(define ones (make-list rows 1.0))

(define (varies-too-little mean criterion dt)
  (format "y: varies too little about its mean of ~a for '~a in ~a; use #:split-criterion 'mse~a"
          mean
          criterion
          dt
          (if (eq? dt 'float32) ", or float64 for X and y" "")))

(define (weighing criterion-weight)
  `((bootstrap . #f) (weights float32 ,@(with-at-9 criterion-weight ones))))

;; Each row is a criterion, a dtype, what it refuses, the message, and what it
;; takes that is little else.
(define rules
  `((poisson float32
             ((y . ,(with-at-9 -1.0)))
             "y: 'poisson needs targets of at least 0, got -1 at row 9"
             ((y . ,(with-at-9 0.0))))
    (gamma float32
           ((y . ,(with-at-9 0.0)))
           "y: 'gamma needs targets above 0, got 0 at row 9"
           ((y . ,(with-at-9 0.5))))
    (inverse-gaussian float64
                      ((y . ,(with-at-9 -0.5)))
                      "y: 'inverse-gaussian needs targets above 0, got -0.5 at row 9"
                      ((y . ,(with-at-9 0.5))))
    (poisson float32
             ((y . ,(with-at-9 1.0 zeros)))
             ,(string-append "y: 'poisson splits off no targets that add up to 1.19e-06 or less "
                             "in float32, and all but the largest add up to 0")
             ((y . ,(cons 1.0 (drop (with-at-9 1.0 zeros) 1)))))
    (mse float32
         ((y . ,(make-list rows 3.4e37)))
         "y: too large for float32: values up to 3.4e+37 over 4 trees; rescale it"
         ((y . ,(make-list rows 2e37))))
    (mse float32
         ((y . ,(times 1e18)))
         ,(string-append "y: too large for float32: 'mse squares sums of values up to "
                         "2.95e+18 over a weight of 40; rescale it")
         ((y . ,(times 5e16))))
    (mse float32
         ((y . ,(times 1e-19)))
         ,(string-append "y: too small for float32: 'mse squares sums of a deviation of "
                         "5.77e-20 over a weight of 40; rescale it")
         ((y . ,(times 1e-18))))
    (mse float32
         ((y . ,(about 1e6)))
         ,(string-append "y: varies by about 0.576 about 1e+06, which a sum over 4 trees "
                         "rounds away in float32; use float64 for X and y, or fewer trees")
         ((y . ,(about 1e5))))
    (mse float32
         ((y . ,(about 32.0)) ,@(weighing 1e-14))
         ,(string-append "sample-weight: weights from 1e-14 that add up to 39 lose 'mse's "
                         "gains in float32; use float64 or #:bootstrap #t")
         ((y . ,(about 32.0)) ,@(weighing 0.01)))
    ,@(for*/list ([criterion (in-list '(poisson gamma inverse-gaussian))]
                  [dt (in-list '(float32 float64))])
        (match-define (list far mean near)
          (case dt
            [(float32) (list 4096.0 "4.1e+03" 16.0)]
            [(float64) (list (expt 2.0 28) "2.68e+08" (expt 2.0 16))]))
        `(,criterion ,dt
                     ((y . ,(about far)))
                     ,(varies-too-little mean criterion dt)
                     ((y . ,(about near)))))
    (poisson float32
             ((y . ,(times 1e-9)))
             ,(string-append "y: too small for float32: 'poisson splits off no targets that add "
                             "up to 1.19e-06 or less, and one adds 1.97e-09 on average; rescale "
                             "it")
             ((y . ,(times 1e-5))))
    (gamma float32
           ((y . ,(times 1e-7)))
           ,(string-append "y: too small for float32: 'gamma splits off no targets that add up "
                           "to 1.19e-06 or less, and one adds 1.97e-07 on average; rescale it")
           ((y . ,(times 1e-5))))
    (inverse-gaussian
     float32
     ((y . ,(times 1e36)))
     ,(string-append "y: 'inverse-gaussian's terms reach 1.18e+38 in float32, for values "
                     "from 1e+36 to 2.95e+36 over a weight of 40; rescale it")
     ((y . ,(times 1e32))))
    (inverse-gaussian
     float32
     ,(weighing 1e-20)
     ,(string-append "sample-weight: 'inverse-gaussian squares a weight of 1e-20, which "
                     "is 0 in float32; rescale the weights")
     ,(weighing 0.01))))

(test-gpu "targets that a criterion cannot take are refused, and some little else are taken"
  (for ([rule (in-list rules)])
    (match-define (list criterion dt refused message taken) rule)
    (define options `((split-criterion . ,criterion) (dtype . ,dt) (n-estimators . 4)))
    (check-refusals (list (list* message (append refused options))))
    (test-case (format "not: ~a" message)
      (check-not-exn (lambda () (fit-of (make-immutable-hasheq (append taken options))))))))
