#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/label-codes prop:label-codes)
         (only-in cuml/core/private/labels class-weights/who label-codes/who label-kind?)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in racket/flonum
                  fl*
                  fl+
                  fl-
                  fl/
                  fl>
                  fl>=
                  flabs
                  flsingle
                  flvector-length
                  flvector-ref
                  flvector-set!
                  for/flvector
                  in-flvector
                  make-flvector)
         (only-in racket/match match match-define struct*)
         (only-in raft device-vector->list)
         (only-in "native.rkt" svm-label-jobs))

(provide (struct-out svc-multiclass-result)
         binary-problems
         class-multipliers
         class-multipliers/who
         class-weight-value/who
         first-maxima
         ovo-scores
         ovr-rows
         problem-count
         shape-value/who)

(define (problem-count k shape)
  (match shape
    ['ovo (quotient (* k (sub1 k)) 2)]
    ['ovr k]))

(define shapes '(ovo ovr))

(struct svc-multiclass-result
        (estimators classes label-kind decision-function-shape class-weight n-features-in)
  #:guard
  (lambda (estimators classes kind shape cw d name)
    (define k (and (list? classes) (length classes)))
    (cond
      [(not (label-kind? kind))
       (logic-error "~a: label-kind: expected the label kind of a fitted result, got ~e" name kind)]
      [(not (memq shape shapes))
       (logic-error "~a: decision-function-shape: expected 'ovo or 'ovr, got ~e" name shape)]
      [(not (and k (>= k 3)))
       (logic-error "~a: classes: expected a list of at least three classes, got ~e" name classes)]
      [(not (and (list? estimators) (= (length estimators) (problem-count k shape))))
       (logic-error "~a: estimators: expected ~a binary fits for ~a classes, got ~e"
                    name
                    (problem-count k shape)
                    k
                    estimators)]
      [else (values estimators classes kind shape cw d)]))
  #:property prop:label-codes
  (lambda (who result y resources)
    (match-define (struct* svc-multiclass-result ([classes classes] [label-kind kind])) result)
    (label-codes/who who svm-label-jobs classes kind y resources)))

(define/who (shape-value who shape)
  (if (memq shape shapes)
      shape
      (logic-error "~a: decision-function-shape: expected 'ovo or 'ovr, got ~e" who shape)))

(define (positive-weight? v)
  (and (real? v) (< 0.0 (real->double-flonum v) +inf.0)))

(define/who (class-weight-value who cw)
  (if (or (not cw)
          (eq? cw 'balanced)
          (and (hash? cw)
               (for/and ([v (in-hash-values cw)])
                 (positive-weight? v))))
      cw
      (logic-error
       "~a: class-weight: expected #f, 'balanced or a hash from labels to positive finite reals, got ~e"
       who
       cw)))

(define (binary-problems k shape)
  (match shape
    ['ovo
     (for*/list ([i (in-range k)]
                 [j (in-range (add1 i) k)])
       (cons i j))]
    ['ovr
     (for/list ([c (in-range k)])
       (cons -1 c))]))

(define (narrowed dt v)
  (if (eq? dt 'float32)
      (flsingle v)
      v))

(define (balanced classes codes dt)
  (define k (length classes))
  (define counts (make-vector k 0))
  (for ([c (in-list codes)])
    (vector-set! counts c (add1 (vector-ref counts c))))
  (define n (length codes))
  (for/list ([n_c (in-vector counts)])
    (narrowed dt (real->double-flonum (/ n (* k n_c))))))

(define/who (class-multipliers who kind classes codes cw dt)
  (match cw
    [#f #f]
    ['balanced
     (balanced classes
               (if (list? codes)
                   codes
                   (device-vector->list codes))
               dt)]
    [_ (class-weights/who who kind classes cw)]))

(define (ovo-scores decisions k)
  (define pairs (binary-problems k 'ovo))
  (define m
    (match decisions
      [(cons d _) (flvector-length d)]
      ['() 0]))
  (for/list ([r (in-range m)])
    (define votes (make-flvector k 0.0))
    (define sums (make-flvector k 0.0))
    (for ([d (in-list decisions)]
          [pair (in-list pairs)])
      (match-define (cons i j) pair)
      (define v (flvector-ref d r))
      (flvector-set! sums i (fl- (flvector-ref sums i) v))
      (flvector-set! sums j (fl+ (flvector-ref sums j) v))
      (define winner (if (fl>= v 0.0) j i))
      (flvector-set! votes winner (fl+ (flvector-ref votes winner) 1.0)))
    (for/flvector #:length k
                  ([vote (in-flvector votes)] [s (in-flvector sums)])
                  (fl+ vote (fl/ s (fl* 3.0 (fl+ (flabs s) 1.0)))))))

(define (ovr-rows decisions)
  (define m
    (match decisions
      [(cons d _) (flvector-length d)]
      ['() 0]))
  (for/list ([r (in-range m)])
    (for/flvector #:length (length decisions) ([d (in-list decisions)]) (flvector-ref d r))))

(define (first-maxima rows)
  (for/list ([row (in-list rows)])
    (let loop ([best 0]
               [c 1])
      (cond
        [(= c (flvector-length row)) best]
        [(fl> (flvector-ref row c) (flvector-ref row best)) (loop c (add1 c))]
        [else (loop best (add1 c))]))))
