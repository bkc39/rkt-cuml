#lang racket/base

(require (only-in cuml/svm
                  svc-decision-function
                  svc-fit
                  svc-multiclass-result
                  svc-multiclass-result?
                  svc-predict)
         (only-in racket/list index-of make-list)
         (only-in racket/match match match-define struct*)
         (only-in rackunit check-pred test-case)
         (only-in raft list->device-vector)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/linear-data.rkt" dtypes on-matrix)
         (only-in "private/svm-data.rkt" check-refused dyadic-blobs refusal-rows shapes)
         (only-in "private/svm-multiclass.rkt" law-blobs))

(define-values (rows labels) (law-blobs 3))

(define-values (_binary-rows binary-labels) (dyadic-blobs 120 3 7))

(define first-one (index-of labels 1))

(define first-two (index-of labels 2))

(define (with-row at row)
  (for/list ([r (in-list rows)]
             [i (in-naturals)])
    (if (= i at) row r)))

(define (zero-for classes)
  (for/list ([l (in-list labels)])
    (if (memv l classes) 0.0 1.0)))

(define flat-pair
  (for/list ([r (in-list rows)]
             [l (in-list labels)])
    (if (< l 2)
        '(1.5 1.5 1.5)
        r)))

(define cw-refusal
  "svc-fit: class-weight: expected #f, 'balanced or a hash from labels to positive finite reals, got ")

(define fit-rows
  (refusal-rows
   `(["svc-fit: decision-function-shape: expected 'ovo or 'ovr, got 'ova"
      (#:decision-function-shape . ova)]
     ["svc-fit: decision-function-shape: expected 'ovo or 'ovr, got 'ova"
      (#:decision-function-shape . ova)
      (y . ,binary-labels)]
     [,cw-refusal (#:class-weight . (1 2))]
     [,cw-refusal (#:class-weight . -1)]
     [,cw-refusal (#:class-weight . "balanced")]
     [,cw-refusal (#:class-weight . ,(hash 0 0))]
     [,cw-refusal (#:class-weight . ,(hash 0 +inf.0))]
     [,cw-refusal (#:class-weight . ,(hash 0 1e-400))]
     [,cw-refusal (#:class-weight . ,(hash 0 (expt 10 -400)))]
     [,cw-refusal (#:class-weight . ,(hash 0 (expt 10 400)))]
     [,cw-refusal (#:class-weight . ,(hash 0 "a"))]
     ["svc-fit: y: expected at least two classes, got one (0)" (y . ,(make-list (length labels) 0))]
     ["svc-fit: class-weight: keys " (#:class-weight . ,(hash 1 2.0 1.0 3.0))]
     ["svc-fit: class-weight: classes (1 2) are not in class-weight"
      (#:class-weight . ,(hash 0 2.0 7 1.0))]
     ["svc-fit: sample-weight: class 1 has no row of positive weight"
      (host-weights . ,(zero-for '(1 2)))]
     ["svc-fit: sample-weight: class 1 has no row of positive weight"
      (#:decision-function-shape . ovr)
      (host-weights . ,(zero-for '(1 2)))]
     ["svc-fit: sample-weight: class 2 has no row of positive weight"
      (host-weights . ,(zero-for '(2)))]
     ["svc-fit: sample-weight: class 0 has no row of positive weight"
      (host-weights . ,(zero-for '(0 1 2)))]
     ["svc-fit: sample-weight: class 0 has no row of positive weight"
      (#:decision-function-shape . ovr)
      (host-weights . ,(zero-for '(0 1 2)))]
     ["svc-fit: gamma 'scale: X has zero variance; pass a numeric #:gamma; fitting class 0 against class 1"
      (X . ,flat-pair)]
     [,(format
        "svc-fit: X: row ~a, column 0: expected a finite value, got nan; fitting class 0 against class 2"
        first-two)
      (X . ,(with-row first-two '(+nan.0 0.0 0.0)))]
     [,(format
        "svc-fit: X: row ~a, column 0: expected a finite value, got nan; fitting class 0 against the rest"
        first-two)
      (#:decision-function-shape . ovr)
      (X . ,(with-row first-two '(+nan.0 0.0 0.0)))])))

(define float32-rows
  (refusal-rows
   `([,(format
        "svc-fit: class-weight: row ~a: the weight times its class weight overflows float32; rescale the class weights; fitting class 0 against class 1"
        first-one)
      (#:class-weight . ,(hash 1 1e10))
      (host-weights . ,(for/list ([i (in-range (length labels))])
                         (if (= i first-one) 1e30 1.0)))]
     [,(format
        "svc-fit: class-weight: row ~a: C*w overflows float32; lower #:C or rescale the weights; fitting class 0 against class 1"
        first-one)
      (#:C . 1e10)
      (#:class-weight . ,(hash 1 1e30))]
     ["svc-fit: class-weight: class 1: 1e-50 rounds to 0 in float32"
      (#:class-weight . ,(hash 1 1e-50))])))

(define (fit-call dt row)
  (define X (on-matrix (hash-ref row 'X rows) dt))
  (define y (hash-ref row 'y labels))
  (define given
    (for/hasheq ([(key v) (in-hash row)]
                 #:when (keyword? key))
      (values key v)))
  (define kws
    (match (hash-ref row 'host-weights #f)
      [#f given]
      [w (hash-set given '#:sample-weight (list->device-vector w #:dtype dt))]))
  (define pairs (sort (hash->list kws) keyword<? #:key car))
  (lambda () (keyword-apply svc-fit (map car pairs) (map cdr pairs) (list X y))))

(test-gpu "every multiclass fit refusal, in both dtypes, in order"
  (for* ([dt (in-list dtypes)]
         [row (in-list fit-rows)])
    (define message (hash-ref row 'message))
    (test-case (format "~a ~a" dt message)
      (check-refused message (fit-call dt row)))))

(test-gpu "a float32 fold or penalty that overflows is refused, naming its row of X"
  (for ([row (in-list float32-rows)])
    (define message (hash-ref row 'message))
    (test-case message
      (check-refused message (fit-call 'float32 row)))))

(test-gpu "a class-weight key that names no class is accepted when no class is missing"
  (for ([shape (in-list shapes)])
    (check-pred svc-multiclass-result?
                (svc-fit (on-matrix rows 'float64)
                         labels
                         #:decision-function-shape shape
                         #:class-weight (hash 0 2.0 1 1.0 2 0.5 7 1.0)))))

(test-gpu "predict and decision refuse what is no svc result"
  (for ([apply-svc (in-list (list svc-predict svc-decision-function))]
        [who (in-list '(svc-predict svc-decision-function))])
    (check-refused (format "~a: result: expected an svc-result or svc-multiclass-result, got 'r" who)
                   (lambda () (apply-svc 'r (on-matrix rows 'float64))))
    (define m (svc-fit (on-matrix rows 'float64) labels))
    (check-refused (format "~a: X: expected a device-matrix of float64, got" who)
                   (lambda () (apply-svc m (on-matrix rows 'float32))))
    (check-refused (format "~a: X: expected 3 columns, got 2" who)
                   (lambda () (apply-svc m (on-matrix '((1.0 2.0)) 'float64))))))

(define forged-rows
  (refusal-rows
   `(["svc-multiclass-result: estimators: expected svc-results, got '(1 2 3)" (estimators . (1 2 3))]
     ["svc-multiclass-result: class-weight: expected 3 flonums, got '(1 1 1)"
      (class-weight . (1 1 1))]
     ["svc-multiclass-result: class-weight: expected 3 flonums, got '(1.0)" (class-weight . (1.0))]
     ["svc-multiclass-result: n-features-in: expected an exact positive integer, got 0"
      (n-features-in . 0)])))

(test-gpu "predict and decision refuse a forged multiclass result"
  (define X (on-matrix rows 'float64))
  (match-define (struct* svc-multiclass-result
                         ([estimators estimators] [classes classes]
                                                  [label-kind kind]
                                                  [decision-function-shape shape]
                                                  [class-weight cw]
                                                  [n-features-in d]))
    (svc-fit X labels))
  (for* ([apply-svc (in-list (list svc-predict svc-decision-function))]
         [row (in-list forged-rows)])
    (define message (hash-ref row 'message))
    (test-case message
      (check-refused message
                     (lambda ()
                       (apply-svc (svc-multiclass-result (hash-ref row 'estimators estimators)
                                                         classes
                                                         kind
                                                         shape
                                                         (hash-ref row 'class-weight cw)
                                                         (hash-ref row 'n-features-in d))
                                  X))))))
