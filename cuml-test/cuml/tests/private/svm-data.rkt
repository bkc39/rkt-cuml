#lang racket/base

(require (only-in cuml exn:fail:cuml?)
         (only-in cuml/svm
                  svc-decision-function
                  svc-fit
                  svc-result-classes
                  svc-result-coef0
                  svc-result-degree
                  svc-result-dual-coef
                  svc-result-gamma
                  svc-result-intercept
                  svc-result-kernel
                  svc-result-n-iter
                  svc-result-n-support
                  svc-result-support
                  svc-result-support-vectors
                  svr-fit
                  svr-predict
                  svr-result-coef0
                  svr-result-degree
                  svr-result-dual-coef
                  svr-result-gamma
                  svr-result-intercept
                  svr-result-kernel
                  svr-result-n-iter
                  svr-result-n-support
                  svr-result-support
                  svr-result-support-vectors
                  svr-result?)
         (only-in math/flonum fltanh)
         (only-in racket/flonum ->fl fl* fl+ fl- flexp flexpt flvector in-flvector)
         (only-in racket/list first)
         (only-in racket/match match match-define match-lambda struct*)
         (only-in racket/math exact-floor)
         (only-in racket/string string-prefix?)
         (only-in rackunit check-pred check-true)
         (only-in raft device-matrix->list* device-vector->list)
         (only-in threading ~>)
         (only-in "blob-data.rkt" normal-source uniform-source)
         (only-in "common-data.rkt" on-vector)
         (only-in "cuml-error.rkt" raised)
         (only-in "linear-data.rkt" dtypes on-matrix))

(provide (struct-out encoding)
         (struct-out gram-source)
         (struct-out svm-case)
         (struct-out svm-fit)
         svr-case
         svr-case-epsilon
         svr-case?
         alternating-weights
         case-fit
         check-refused
         decisions
         dyadic
         dyadic-blobs
         dyadic-multiclass-blobs
         dyadic-regression
         encoded-labels
         fit-tol
         fresh-rows
         gram-case
         gram-kinds
         gram-rows
         kernels
         kkt-cases
         label-encodings
         native-case
         precomputed-cases
         precomputed-weighted-cases
         refusal-rows
         result->svm-fit
         shapes
         svr-kkt-cases
         svr-precomputed-cases
         svr-weighted-cases
         symbols-encoding
         weighted-cases
         with-weights)

(struct svm-case (name X y w C kernel dtype gamma source))

(struct svr-case svm-case (epsilon) #:constructor-name make-svr-case #:omit-define-syntaxes)

(define (svr-case name
                  X
                  y
                  kernel
                  dtype
                  #:w [w #f]
                  #:C [C 1]
                  #:gamma [gamma 'scale]
                  #:epsilon [epsilon 1/10]
                  #:source [source #f])
  (make-svr-case name X y w C kernel dtype gamma source epsilon))

(define (refusal-rows table)
  (map (match-lambda
         [(cons message options) (make-immutable-hasheq (cons (cons 'message message) options))])
       table))

(define (check-refused prefix thunk)
  (define e (raised thunk))
  (check-pred exn:fail:cuml? e prefix)
  (when (exn? e)
    (check-true (string-prefix? (exn-message e) prefix) (exn-message e))))

(struct svm-fit (sv support dual b classes n-support n-iter kernel gamma degree coef0) #:transparent)

(define kernels '(linear poly rbf sigmoid))

(define shapes '(ovo ovr))

(struct encoding (name classes device))

(define symbols-encoding (encoding 'symbols '(no yes) #f))

(define label-encodings
  (list (encoding 'reals '(0 1) #f)
        (encoding 'three-seven '(3 7) #f)
        (encoding 'strings '("no" "yes") #f)
        symbols-encoding
        (encoding 'int32 '(0 1) 'int32)
        (encoding 'int64 '(3 7) 'int64)
        (encoding 'float32 '(0 1) 'float32)
        (encoding 'float64 '(-1 1) 'float64)))

(define (encoded-labels enc codes)
  (match-define (struct* encoding ([classes (list lo hi)] [device device])) enc)
  (define labels
    (for/list ([v (in-list codes)])
      (if (zero? v) lo hi)))
  (if device
      (on-vector labels device)
      labels))

(define dyadic-step (expt 2 -6))

(define (dyadic v)
  (* dyadic-step (~> v inexact->exact (/ dyadic-step) round)))

(define (dyadic-blobs n d seed #:sep [sep 3/2] #:flip [flip 1/20])
  (define next (normal-source seed))
  (define coin (uniform-source (+ seed 7919)))
  (define shift (/ sep (sqrt d)))
  (for/lists (rows labels #:result (values rows labels))
             ([_ (in-range n)])
             (define label (if (< (coin) 0.5) 0 1))
             (define row
               (for/list ([_ (in-range d)])
                 (dyadic (+ (next) (* shift (- (* 2 label) 1))))))
             (values row
                     (if (< (coin) flip)
                         (- 1 label)
                         label))))

(define multiclass-step (expt 2 -8))

(define (on-multiclass-grid v)
  (* multiclass-step (~> v inexact->exact (/ multiclass-step) round)))

(define (dyadic-multiclass-blobs n d k seed #:sep [sep 3/2])
  (define next (normal-source seed))
  (define pick (uniform-source (+ seed 7919)))
  (define centres
    (for/vector #:length k
                ([_ (in-range k)])
      (for/list ([_ (in-range d)])
        (* 2 sep (next)))))
  (for/lists (rows labels #:result (values rows labels))
             ([_ (in-range n)])
             (define label (exact-floor (* k (pick))))
             (values (for/list ([c (in-list (vector-ref centres label))])
                       (on-multiclass-grid (+ c (next))))
                     label)))

(define (fresh-rows n d seed)
  (define-values (rows _labels) (dyadic-blobs n d (+ seed 1000003)))
  rows)

(define (dyadic-regression n d seed)
  (define next (normal-source seed))
  (define direction
    (for/list ([_ (in-range d)])
      (next)))
  (for/lists (rows targets #:result (values rows targets))
             ([_ (in-range n)])
             (define row
               (for/list ([_ (in-range d)])
                 (dyadic (next))))
             (define wave (sin (for/sum ([x (in-list row)] [w (in-list direction)]) (* x w))))
             (values row (dyadic (+ wave (/ (first row) 2) (* 0.3 (next)))))))

(define law-shapes '((120 3) (300 4)))
(define law-seeds '(1 2 3))
(define law-penalties '(1/10 1 10))
(define svr-epsilons '(0 1/10 1/2))

(define (svc-variant name X y w C kernel dt #:source [source #f])
  (svm-case name X y w C kernel dt 'scale source))

(define ((svr-variant epsilon) name X y w C kernel dt #:source [source #f])
  (svr-case (format "~a epsilon ~a" name epsilon)
            X
            y
            kernel
            dt
            #:w w
            #:C C
            #:epsilon epsilon
            #:source source))

(struct gram-source (points kernel gamma degree coef0))

(define (fl-dot a b)
  (for/fold ([s 0.0])
            ([x (in-flvector a)]
             [z (in-flvector b)])
    (fl+ s (fl* x z))))

(define (squared-distance a b)
  (for/fold ([s 0.0])
            ([x (in-flvector a)]
             [z (in-flvector b)])
    (define e (fl- x z))
    (fl+ s (fl* e e))))

(define ((gram-value source) a b)
  (match-define (struct* gram-source ([kernel kernel] [gamma g] [degree degree] [coef0 c])) source)
  (define γ (real->double-flonum g))
  (define c₀ (real->double-flonum c))
  (match kernel
    ['linear (fl-dot a b)]
    ['poly (flexpt (fl+ (fl* γ (fl-dot a b)) c₀) (->fl degree))]
    ['rbf (flexp (fl* (fl- 0.0 γ) (squared-distance a b)))]
    ['sigmoid (fltanh (fl+ (fl* γ (fl-dot a b)) c₀))]))

(define (flonum-rows rows)
  (for/list ([row (in-list rows)])
    (apply flvector (map real->double-flonum row))))

(define (gram-rows source rows)
  (define k (gram-value source))
  (define points (flonum-rows (gram-source-points source)))
  (for/list ([row (in-list (flonum-rows rows))])
    (for/list ([p (in-list points)])
      (k row p))))

(define (gram-case name points y dt #:kernel [kernel 'linear] #:gamma [γ 1] #:epsilon [epsilon #f])
  (define source (gram-source points kernel γ 3 0))
  (define G (gram-rows source points))
  (if epsilon
      (svr-case name G y 'precomputed dt #:epsilon epsilon #:source source)
      (svm-case name G y #f 1 'precomputed dt 'scale source)))

(define (case-with c
                   #:X [X (svm-case-X c)]
                   #:w [w (svm-case-w c)]
                   #:kernel [kernel (svm-case-kernel c)]
                   #:gamma [γ (svm-case-gamma c)]
                   #:source [source (svm-case-source c)])
  (match-define (struct* svm-case ([name name] [y y] [C C] [dtype dt])) c)
  (if (svr-case? c)
      (svr-case name
                X
                y
                kernel
                dt
                #:w w
                #:C C
                #:gamma γ
                #:epsilon (svr-case-epsilon c)
                #:source source)
      (svm-case name X y w C kernel dt γ source)))

(define (with-weights c w)
  (case-with c #:w w))

(define (native-case c)
  (match-define (struct* gram-source ([points points] [kernel 'linear] [gamma γ]))
    (svm-case-source c))
  (case-with c #:X points #:kernel 'linear #:gamma γ #:source #f))

(define gram-kinds '((linear 1 3 0) (poly 1/4 3 1/2) (rbf 1/4 3 0) (sigmoid 1/16 3 1/2)))

(define ((precomputed variant) name X y w C kind dt)
  (define source (apply gram-source X kind))
  (variant name (gram-rows source X) y w C 'precomputed dt #:source source))

(define (kind-name kind)
  (if (pair? kind)
      (first kind)
      kind))

(define (grid-cases data
                    weights-of
                    variants
                    tag
                    #:kinds [kinds kernels]
                    #:penalties [penalties law-penalties])
  (for*/list ([dt (in-list dtypes)]
              [kind (in-list kinds)]
              [shape (in-list law-shapes)]
              [seed (in-list law-seeds)]
              [C (in-list penalties)]
              [variant (in-list variants)])
    (match-define (list n d) shape)
    (define-values (X y) (data n d (+ seed (* 31 n))))
    (variant (format "~a ~a ~a ~ax~a seed ~a C ~a" tag dt (kind-name kind) n d seed C)
             X
             y
             (weights-of seed n)
             C
             kind
             dt)))

(define (unweighted _seed _n)
  #f)

(define dyadic-weights #(0 1/2 1 2))

(define (drawn-weights seed n)
  (define pick (uniform-source (+ seed 4049)))
  (for/list ([_ (in-range n)])
    (vector-ref dyadic-weights (min 3 (exact-floor (* 4 (pick)))))))

(define (alternating-weights n)
  (for/list ([i (in-range n)])
    (if (even? i) 1.0 2.0)))

(define (kkt-cases)
  (grid-cases dyadic-blobs unweighted (list svc-variant) "kkt"))

(define (weighted-cases)
  (grid-cases dyadic-blobs drawn-weights (list svc-variant) "weighted"))

(define (svr-kkt-cases)
  (grid-cases dyadic-regression unweighted (map svr-variant svr-epsilons) "svr kkt"))

(define (svr-weighted-cases)
  (grid-cases dyadic-regression drawn-weights (list (svr-variant 1/10)) "svr weighted"))

(define (precomputed-cases)
  (grid-cases dyadic-blobs unweighted (list (precomputed svc-variant)) "gram" #:kinds gram-kinds))

(define (svr-precomputed-cases)
  (grid-cases dyadic-regression
              unweighted
              (list (precomputed (svr-variant 1/10)))
              "svr gram"
              #:kinds gram-kinds))

(define (precomputed-weighted-cases)
  (append (grid-cases dyadic-blobs
                      drawn-weights
                      (list (precomputed svc-variant))
                      "weighted gram"
                      #:kinds gram-kinds
                      #:penalties '(1))
          (grid-cases dyadic-regression
                      drawn-weights
                      (list (precomputed (svr-variant 1/10)))
                      "svr weighted gram"
                      #:kinds gram-kinds
                      #:penalties '(1))))

(define fit-tol 1e-3)

(define (case-fit c #:tol [tol fit-tol] #:cache-size [cache-size 1024.0] #:X [given #f])
  (match-define (struct* svm-case
                         ([X rows] [y y] [w w] [C C] [kernel kernel] [dtype dt] [gamma gamma]))
    c)
  (define X (or given (on-matrix rows dt)))
  (define weights (on-vector (and w (map exact->inexact w)) dt))
  (match c
    [(? svr-case?)
     (svr-fit X
              (on-vector (map exact->inexact y) dt)
              #:sample-weight weights
              #:kernel kernel
              #:gamma gamma
              #:C (exact->inexact C)
              #:epsilon (exact->inexact (svr-case-epsilon c))
              #:tol tol
              #:cache-size cache-size)]
    [_
     (svc-fit X
              y
              #:sample-weight weights
              #:kernel kernel
              #:gamma gamma
              #:C (exact->inexact C)
              #:tol tol
              #:cache-size cache-size)]))

(define (result->svm-fit r)
  (define svr? (svr-result? r))
  (define (part svc-get svr-get)
    ((if svr? svr-get svc-get) r))
  (match-define (list dual) (device-matrix->list* (part svc-result-dual-coef svr-result-dual-coef)))
  (match-define (list b) (device-vector->list (part svc-result-intercept svr-result-intercept)))
  (define sv (part svc-result-support-vectors svr-result-support-vectors))
  (svm-fit (and sv (device-matrix->list* sv))
           (device-vector->list (part svc-result-support svr-result-support))
           dual
           b
           (and (not svr?) (svc-result-classes r))
           (if svr?
               (list (svr-result-n-support r))
               (svc-result-n-support r))
           (part svc-result-n-iter svr-result-n-iter)
           (part svc-result-kernel svr-result-kernel)
           (part svc-result-gamma svr-result-gamma)
           (part svc-result-degree svr-result-degree)
           (part svc-result-coef0 svr-result-coef0)))

(define (decisions r X)
  (device-vector->list (match r
                         [(? svr-result?) (svr-predict r X)]
                         [_ (svc-decision-function r X)])))
