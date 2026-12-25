#lang racket/base

(require (only-in cuml native-model-release! native-model-released? with-native-models)
         (only-in cuml/cluster
                  hdbscan-all-points-membership-vectors
                  hdbscan-approximate-predict
                  hdbscan-fit
                  hdbscan-membership-vector
                  hdbscan-prediction-labels
                  hdbscan-prediction-probabilities
                  hdbscan-result-labels
                  hdbscan-result-model)
         (only-in racket/list count index-of make-list split-at take)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-exn check-true test-case)
         (only-in raft device-matrix->list* device-vector->list dtype list*->device-matrix shape)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in threading ~>)
         (only-in "private/common-data.rkt" repeat-each)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/estimator-data.rkt" apply-options)
         (only-in "private/hdbscan-data.rkt"
                  alternate
                  alternate-matrix
                  dataset
                  fit-lists
                  label-count
                  prediction->lists))

(define (labels-of result)
  (device-vector->list (hdbscan-result-labels result)))

(define (predicted result X)
  (prediction->lists (hdbscan-approximate-predict result X)))

(define (row-sums-at-most-one? matrix)
  (for/and ([row (in-list matrix)])
    (<= (apply + row) (+ 1.0 1e-6))))

(define (entries-in-unit? matrix)
  (for*/and ([row (in-list matrix)]
             [x (in-list row)])
    (<= 0.0 x 1.0)))

(test-gpu "AP1: predictions are int64 labels in [-1, k) and float32 probabilities in [0, 1]"
  (define result (hdbscan-fit (alternate-matrix 'b50 0)))
  (define k (label-count (labels-of result)))
  (define p (hdbscan-approximate-predict result (alternate-matrix 'b50 1)))
  (check-equal? (map (lambda (a) (list (dtype a) (shape a)))
                     (list (hdbscan-prediction-labels p) (hdbscan-prediction-probabilities p)))
                '((int64 (150)) (float32 (150))))
  (check-true (andmap (lambda (l) (<= -1 l (sub1 k)))
                      (device-vector->list (hdbscan-prediction-labels p))))
  (check-true (andmap (lambda (x) (<= 0.0 x 1.0))
                      (device-vector->list (hdbscan-prediction-probabilities p)))))

(define (sixteenths rows)
  (for/list ([row (in-list rows)])
    (for/list ([x (in-list row)])
      (/ (round (* 16.0 x)) 16.0))))

(test-gpu "AP2: under eom, predicting the training rows gives their fit labels"
  (for ([c (in-list
            (list
             (list "b50" (dataset 'b50) (hasheq))
             (list "b10" (dataset 'b10) (hasheq))
             (list "one-blob, allow-single" (dataset 'one-blob) (hasheq 'allow-single-cluster #t))
             (list "b10, epsilon 3" (dataset 'b10) (hasheq 'cluster-selection-epsilon 3.0))
             (list "b50 in sixteenths, x10" (repeat-each (sixteenths (dataset 'b50)) 10) (hasheq))))])
    (match-define (list name rows options) c)
    (test-case name
      (define X (list*->device-matrix rows #:dtype 'float32))
      (define result (apply-options hdbscan-fit options X))
      (match-define (list labels _) (predicted result X))
      (check-equal? labels (labels-of result)))))

(test-gpu "AP2 departs on 8 rows where float32 leaves ten-fold duplicates apart (upstream)"
  (define X (list*->device-matrix (repeat-each (dataset 'b50) 10) #:dtype 'float32))
  (define result (hdbscan-fit X))
  (match-define (list labels _) (predicted result X))
  (check-equal? (count (lambda (a b) (not (= a b))) labels (labels-of result)) 8))

(define (noise-model)
  (hdbscan-fit (list*->device-matrix (dataset 'identical) #:dtype 'float32)))

(test-gpu "AP3: a model without clusters predicts noise"
  (check-equal? (predicted (noise-model)
                           (~> (dataset 'b50) (take 7) (list*->device-matrix #:dtype 'float32)))
                (list (make-list 7 -1) (make-list 7 0.0))))

(test-gpu "AP4: predicting two halves is predicting the whole"
  (define result (hdbscan-fit (alternate-matrix 'b10 0)))
  (define-values (front back) (split-at (alternate (dataset 'b10) 1) 75))
  (define whole (predicted result (list*->device-matrix (append front back) #:dtype 'float32)))
  (match-define (list first-half second-half)
    (for/list ([rows (in-list (list front back))])
      (predicted result (list*->device-matrix rows #:dtype 'float32))))
  (check-equal? whole (map append first-half second-half)))

(define (argmax-index row)
  (index-of row (apply max row)))

(test-gpu "MV1: all-points memberships are n x k, bounded, and their argmax is the label"
  (for ([name (in-list '(b50 b10 moons))])
    (test-case (symbol->string name)
      (define rows (dataset name))
      (define result (hdbscan-fit (list*->device-matrix rows #:dtype 'float32)))
      (define labels (labels-of result))
      (define k (label-count labels))
      (define m (hdbscan-all-points-membership-vectors result))
      (check-equal? (list (dtype m) (shape m)) (list 'float32 (list (length rows) k)))
      (define matrix (device-matrix->list* m))
      (check-true (entries-in-unit? matrix))
      (check-true (row-sums-at-most-one? matrix))
      (check-equal?
       (count (lambda (row l) (and (>= l 0) (not (= (argmax-index row) l)))) matrix labels)
       0))))

(test-gpu "MV2: held-out memberships are m x k with row sums at most 1"
  (for ([name (in-list '(b50 b10 moons))])
    (test-case (symbol->string name)
      (define result (hdbscan-fit (alternate-matrix name 0)))
      (define k (label-count (labels-of result)))
      (define held-out (alternate (dataset name) 1))
      (define m (hdbscan-membership-vector result (list*->device-matrix held-out #:dtype 'float32)))
      (check-equal? (shape m) (list (length held-out) k))
      (check-true (row-sums-at-most-one? (device-matrix->list* m))))))

(test-gpu "MV3: a model without clusters has empty memberships"
  (define result (noise-model))
  (check-equal? (shape (hdbscan-all-points-membership-vectors result)) '(100 0))
  (check-equal? (shape (hdbscan-membership-vector
                        result
                        (~> (dataset 'b50) (take 7) (list*->device-matrix #:dtype 'float32))))
                '(7 0)))

(test-gpu "MV4: the batch size does not change the memberships"
  (define result (hdbscan-fit (alternate-matrix 'moons 0)))
  (define held-out (alternate-matrix 'moons 1))
  (define (both batch)
    (list (device-matrix->list* (hdbscan-all-points-membership-vectors result #:batch-size batch))
          (device-matrix->list* (hdbscan-membership-vector result held-out #:batch-size batch))))
  (define reference (both 4096))
  (for ([batch (in-list '(1 7))])
    (test-case (format "batch ~a" batch)
      (check-equal? (both batch) reference))))

(define procedures
  (list (cons 'hdbscan-approximate-predict (lambda (r X) (hdbscan-approximate-predict r X)))
        (cons 'hdbscan-membership-vector (lambda (r X) (hdbscan-membership-vector r X)))
        (cons 'hdbscan-all-points-membership-vectors
              (lambda (r _X) (hdbscan-all-points-membership-vectors r)))))

(test-gpu "NM1: a released model refuses every prediction and keeps its arrays"
  (define X (list*->device-matrix (dataset 'b50) #:dtype 'float32))
  (define result (hdbscan-fit X))
  (define before (fit-lists result))
  (native-model-release! (hdbscan-result-model result))
  (check-true (native-model-released? (hdbscan-result-model result)))
  (for ([p (in-list procedures)])
    (match-define (cons name call) p)
    (test-case (symbol->string name)
      (check-cuml-error 'logic
                        (format "~a: model: expected a live model, got a released one" name)
                        (lambda () (call result X)))))
  (check-equal? (fit-lists result) before)
  (native-model-release! (hdbscan-result-model result))
  (check-true (native-model-released? (hdbscan-result-model result))))

(test-gpu "NM1: with-native-models releases its models when its body raises"
  (define result (hdbscan-fit (list*->device-matrix (dataset 'b10) #:dtype 'float32)))
  (check-exn #rx"^inside$"
             (lambda () (with-native-models ([m (hdbscan-result-model result)]) (error "inside"))))
  (check-true (native-model-released? (hdbscan-result-model result))))
