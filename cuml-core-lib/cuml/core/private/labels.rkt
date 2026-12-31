#lang racket/base

(require (for-syntax racket/base
                     (only-in syntax/parse/pre expr id))
         (only-in racket/list remove-duplicates)
         (only-in racket/match match match-define)
         (only-in raft device-vector->list device-vector? dtype list->device-vector shape)
         (only-in raft/unsafe deposit->list)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "define-who.rkt" define/who)
         (only-in "deposit.rkt" deposit-for/who)
         (only-in "logic-error.rkt" logic-error))

(provide (struct-out label-jobs)
         class-codes/who
         class-weight-value/who
         class-weights/who
         classes-of-kind?
         class-view
         decode-labels
         define-label-jobs
         device-kind
         device-kind?
         fit-labels/who
         increasing-classes?
         label-codes/who
         label-dtypes
         label-kind?
         list-kind?
         weight-view/who
         y-kind/who
         y-rows/who
         y-targets/who)

(define label-dtypes '(int32 int64 float32 float64))

(struct label-jobs (classes encode))

(define-syntax-parse-rule (define-label-jobs jobs:id parameter:id classes-job:expr encode-job:expr)
  (begin
    (define parameter (make-parameter classes-job #f 'parameter))
    (define jobs (label-jobs (lambda args (apply (parameter) args)) encode-job))))

(struct label-kind ())
(struct list-kind label-kind (member? <? key unified?))
(struct device-kind label-kind (dtype))

(define (label-member? kind v)
  (match kind
    [(device-kind (or 'int32 'int64)) (exact-integer? v)]
    [(? device-kind?) (real? v)]
    [_ ((list-kind-member? kind) v)]))

(define (classes-of-kind? kind classes)
  (and (list? classes)
       (for/and ([c (in-list classes)])
         (label-member? kind c))))

(define (increasing-classes? kind classes)
  (match classes
    [(cons _ rest)
     (define <?
       (if (device-kind? kind)
           <
           (list-kind-<? kind)))
     (for/and ([a (in-list classes)]
               [b (in-list rest)])
       (<? a b))]
    [_ #t]))

(define (key-of kind v #:unify? [unify? #f])
  ((list-kind-key kind) unify? v))

(define (real-key unify? v)
  (define u
    (if unify?
        (real->double-flonum v)
        v))
  (and (integer? u) (inexact->exact u)))

(define real-labels
  (list-kind real?
             <
             (lambda (unify? v) (and (real? v) (real-key unify? v)))
             (lambda (vs) (ormap inexact? vs))))

(define (named-labels member? <?)
  (list-kind member? <? (lambda (_unify? v) v) (lambda (_vs) #f)))

(define label-kinds
  (list real-labels (named-labels string? string<?) (named-labels symbol? symbol<?)))

(define (list-kind-of v)
  (for/first ([kind (in-list label-kinds)]
              #:when ((list-kind-member? kind) v))
    kind))

(define (label-table kind classes)
  (for/hash ([c (in-list classes)]
             [i (in-naturals)])
    (values (key-of kind c) i)))

(define/who (y-kind who y)
  (match y
    [(? device-vector?)
     (if (memq (dtype y) label-dtypes)
         (device-kind (dtype y))
         (y-refusal who y))]
    [(? list? (cons (and first (app list-kind-of (? values kind))) _))
     (for ([v (in-list y)]
           #:unless ((list-kind-member? kind) v))
       (logic-error "~a: y: expected labels of one kind (reals, strings or symbols), got ~e and ~e"
                    who
                    first
                    v))
     kind]
    [_ (y-refusal who y)]))

(define (y-refusal who y)
  (logic-error
   "~a: y: expected a device-vector of int32, int64, float32 or float64, or a list of reals, strings or symbols, got ~e"
   who
   y))

(define (host-labels who kind y)
  (define unify? ((list-kind-unified? kind) y))
  (define keys
    (for/list ([v (in-list y)])
      (or (key-of kind v #:unify? unify?)
          (logic-error "~a: y: expected integral class labels, got ~e" who v))))
  (define sorted (sort (remove-duplicates keys) (list-kind-<? kind)))
  (define table (label-table kind sorted))
  (values (if unify?
              (map exact->inexact sorted)
              sorted)
          (map (lambda (key) (hash-ref table key)) keys)))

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

(define/who (class-weights who kind classes cw)
  (host-weights who (if (device-kind? kind) real-labels kind) classes cw))

(define (host-weights who kind classes cw)
  (define named
    (for*/fold ([named (hash)])
               ([(k w) (in-hash cw)]
                #:when ((list-kind-member? kind) k)
                [key (in-value (key-of kind k))]
                #:when key)
      (hash-update named key (lambda (entries) (cons (cons k w) entries)) '())))
  (define (weight-of c)
    (match (hash-ref named (key-of kind c) '())
      [(list) #f]
      [(list (cons _ w)) w]
      [(list* (cons a _) (cons b _) _)
       (logic-error "~a: class-weight: keys ~e and ~e both name class ~e" who a b c)]))
  (define weights (map weight-of classes))
  (define missing
    (for/list ([c (in-list classes)]
               [w (in-list weights)]
               #:unless w)
      c))
  (when (and (pair? missing) (not (= (- (length classes) (length missing)) (hash-count cw))))
    (logic-error "~a: class-weight: classes ~s are not in class-weight" who missing))
  (for/list ([w (in-list weights)])
    (real->double-flonum (or w 1.0))))

(define (device-classes who jobs y resources)
  (define out (deposit-for/who who resources))
  ((label-jobs-classes jobs) who resources y out)
  (match-define (list classes) (deposit->list out))
  (device-vector->list classes))

(define/who (weight-view who w)
  (if (or (not w) (device-vector? w))
      w
      (logic-error "~a: sample-weight: expected a device-vector or #f, got ~e" who w)))

(define (y-length y)
  (match y
    [(? list?) (length y)]
    [(app shape (list n)) n]))

(define/who (y-rows who rows y)
  (define n (y-length y))
  (unless (= n rows)
    (logic-error "~a: y: expected ~a elements, got ~a" who rows n)))

(define/who (y-targets who X y)
  (unless (device-vector? y)
    (logic-error "~a: y: expected a device-vector, got ~e" who y))
  (unless (eq? (dtype y) (dtype X))
    (logic-error "~a: y: expected dtype ~a (X's), got ~a" who (dtype X) (dtype y))))

(define (class-weighted? who rows y cw)
  (cond
    [(hash? cw)
     (y-rows/who who rows y)
     #t]
    [else #f]))

(define (class-weight-view who kind classes cw resources)
  (list->device-vector (host-weights who kind classes cw) #:dtype 'float64 #:resources resources))

(define/who (fit-labels who jobs kind rows y cw resources)
  (match kind
    [(? device-kind?)
     (values
      y
      #f
      (and (class-weighted? who rows y cw)
           (positive? rows)
           (class-weight-view who real-labels (device-classes who jobs y resources) cw resources)))]
    [_
     (define-values (classes codes) (host-labels who kind y))
     (values (list->device-vector codes #:dtype 'int32 #:resources resources)
             classes
             (and (class-weighted? who rows y cw)
                  (class-weight-view who kind classes cw resources)))]))

(define (class-view kind classes resources)
  (match kind
    [(device-kind dt) (list->device-vector classes #:dtype dt #:resources resources)]
    [(? list-kind?) #f]))

(define/who (label-codes who jobs classes kind y resources)
  (match kind
    [(? device-kind?)
     (define out (deposit-for/who who resources))
     ((label-jobs-encode jobs) who resources y (class-view kind classes resources) out)
     (match-define (list codes) (deposit->list out))
     codes]
    [(? list-kind?)
     (define unify? ((list-kind-unified? kind) classes))
     (define table (label-table kind classes))
     (define (code v)
       (hash-ref table (key-of kind v #:unify? unify?) -1))
     (list->device-vector (map code y) #:dtype 'int32 #:resources resources)]))

(define (require-two-classes who classes)
  (match classes
    [(list only) (logic-error "~a: y: expected at least two classes, got one (~e)" who only)]
    [_ (void)]))

(define/who (class-codes who jobs kind y resources)
  (match kind
    [(? device-kind?)
     (define classes (device-classes who jobs y resources))
     (require-two-classes who classes)
     (values classes (label-codes/who who jobs classes kind y resources))]
    [_
     (define-values (classes codes) (host-labels who kind y))
     (require-two-classes who classes)
     (values classes (list->device-vector codes #:dtype 'int32 #:resources resources))]))

(define (decode-labels classes codes)
  (define table (list->vector classes))
  (map (lambda (c) (vector-ref table c)) (device-vector->list codes)))
