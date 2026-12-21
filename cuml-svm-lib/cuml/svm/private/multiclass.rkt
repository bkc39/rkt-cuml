#lang racket/base

(require (only-in cuml/core/private/define-who define/who)
         (only-in cuml/core/private/label-codes prop:label-codes)
         (only-in cuml/core/private/labels
                  class-weights/who
                  classes-of-kind?
                  label-codes/who
                  label-kind?)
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
         (only-in "native.rkt" svm-label-jobs)
         (only-in "svc-result.rkt" svc-result?))

(provide (struct-out binary-problem)
         (struct-out svc-multiclass-result)
         binary-problems
         class-multipliers
         class-multipliers/who
         class-weight-value/who
         first-maxima
         flvector->list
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
      [(not (classes-of-kind? kind classes))
       (logic-error "~a: classes: expected a list of labels of the result's label kind, got ~e"
                    name
                    classes)]
      [(not (and (list? estimators) (= (length estimators) (problem-count k shape))))
       (logic-error "~a: estimators: expected ~a binary fits for ~a classes, got ~e"
                    name
                    (problem-count k shape)
                    k
                    estimators)]
      [(not (andmap svc-result? estimators))
       (logic-error "~a: estimators: expected svc-results, got ~e" name estimators)]
      [(not (and (list? cw) (= (length cw) k) (andmap flonum? cw)))
       (logic-error "~a: class-weight: expected ~a flonums, got ~e" name k cw)]
      [(not (exact-positive-integer? d))
       (logic-error "~a: n-features-in: expected an exact positive integer, got ~e" name d)]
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

(struct binary-problem (n-classes negative positive))

(define (binary-problems k shape)
  (match shape
    ['ovo
     (for*/list ([i (in-range k)]
                 [j (in-range (add1 i) k)])
       (binary-problem k i j))]
    ['ovr
     (for/list ([c (in-range k)])
       (binary-problem k -1 c))]))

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
  (for/list ([count (in-vector counts)])
    (narrowed dt (real->double-flonum (/ n (* k count))))))

(define (nonzero-multipliers who classes multipliers dt C)
  (define C* (narrowed dt C))
  (for ([c (in-list classes)]
        [v (in-list multipliers)])
    (define v* (narrowed dt v))
    (cond
      [(zero? v*) (logic-error "~a: class-weight: class ~e: ~a rounds to 0 in ~a" who c v dt)]
      [(zero? (narrowed dt (fl* C* v*)))
       (logic-error "~a: class-weight: class ~e: C*~a rounds to 0 in ~a; raise #:C or the weight"
                    who
                    c
                    v
                    dt)]))
  multipliers)

(define/who (class-multipliers who kind classes codes cw dt C)
  (match cw
    [#f #f]
    ['balanced
     (nonzero-multipliers who
                          classes
                          (balanced classes
                                    (if (list? codes)
                                        codes
                                        (device-vector->list codes))
                                    dt)
                          dt
                          C)]
    [_ (nonzero-multipliers who classes (class-weights/who who kind classes cw) dt C)]))

(define (row-count decisions)
  (match decisions
    [(cons d _) (flvector-length d)]
    ['() 0]))

(define (ovo-scores decisions k)
  (define problems (binary-problems k 'ovo))
  (for/list ([r (in-range (row-count decisions))])
    (define votes (make-flvector k 0.0))
    (define sums (make-flvector k 0.0))
    (for ([d (in-list decisions)]
          [problem (in-list problems)])
      (match-define (binary-problem _ i j) problem)
      (define v (flvector-ref d r))
      (flvector-set! sums i (fl- (flvector-ref sums i) v))
      (flvector-set! sums j (fl+ (flvector-ref sums j) v))
      (define winner (if (fl>= v 0.0) j i))
      (flvector-set! votes winner (fl+ (flvector-ref votes winner) 1.0)))
    (for/flvector #:length k
                  ([vote (in-flvector votes)] [s (in-flvector sums)])
                  (fl+ vote (fl/ s (fl* 3.0 (fl+ (flabs s) 1.0)))))))

(define (ovr-rows decisions)
  (for/list ([r (in-range (row-count decisions))])
    (for/flvector #:length (length decisions) ([d (in-list decisions)]) (flvector-ref d r))))

(define (first-maxima rows)
  (for/list ([row (in-list rows)])
    (for/fold ([best 0]
               [top (flvector-ref row 0)]
               #:result best)
              ([v (in-flvector row)]
               [c (in-naturals)])
      (if (fl> v top)
          (values c v)
          (values best top)))))

(define (flvector->list v)
  (for/list ([x (in-flvector v)])
    x))
