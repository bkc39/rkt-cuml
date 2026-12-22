#lang racket/base

(require (only-in cuml
                  fit
                  kneighbors
                  kneighbors-graph
                  native-model-released?
                  nearest-neighbors
                  radius-neighbors-graph
                  with-native-models)
         (only-in cuml/neighbors
                  nearest-neighbors-fit
                  nearest-neighbors-kneighbors
                  nearest-neighbors-kneighbors-graph
                  nearest-neighbors-radius-neighbors-graph
                  nearest-neighbors-result-effective-metric
                  nearest-neighbors-result-effective-p
                  nearest-neighbors-result-fit-method
                  nearest-neighbors-result-index)
         (only-in rackunit check-equal? check-true)
         (only-in raft device-csr-matrix->list* device-matrix->list* list*->device-matrix)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/cuml-error.rkt" check-cuml-error))

(define (X)
  (list*->device-matrix '((0.0 0.0) (1.0 0.0) (0.0 2.0) (5.0 5.0) (6.0 5.0) (5.0 7.0))
                        #:dtype 'float64))

(define (Q)
  (list*->device-matrix '((0.0 0.5) (5.0 5.5)) #:dtype 'float64))

(test-gpu "the manual: fit, the effective metric and the alias refusal"
  (define nn (nearest-neighbors-fit (X) #:n-neighbors 2))
  (check-equal? (nearest-neighbors-result-effective-metric nn) 'euclidean)
  (check-equal? (nearest-neighbors-result-fit-method nn) 'rbc)
  (define ivf (nearest-neighbors-fit (X) #:algorithm 'ivfflat #:nlist 2 #:nprobe 2 #:n-neighbors 2))
  (check-equal? (with-native-models ([index (nearest-neighbors-result-index ivf)])
                                    (define-values (_D I) (nearest-neighbors-kneighbors ivf (Q)))
                                    (device-matrix->list* I))
                '((0 1) (3 4)))
  (check-true (native-model-released? (nearest-neighbors-result-index ivf)))
  (define r1 (nearest-neighbors-fit (X) #:metric 'minkowski #:p 1))
  (check-equal? (nearest-neighbors-result-effective-metric r1) 'manhattan)
  (check-equal? (nearest-neighbors-result-effective-p r1) #f)
  (check-cuml-error 'logic
                    "nearest-neighbors-fit: metric: 'l2 is spelled 'euclidean here"
                    (lambda () (nearest-neighbors-fit (X) #:metric 'l2))))

(test-gpu "the manual: kneighbors with and without X"
  (define nn (nearest-neighbors-fit (X) #:n-neighbors 2))
  (define-values (D I) (nearest-neighbors-kneighbors nn (Q)))
  (check-equal? (device-matrix->list* D) '((0.5 1.1180340051651) (0.5 1.1180340051651)))
  (check-equal? (device-matrix->list* I) '((0 1) (3 4)))
  (check-equal? (device-matrix->list* D) '((0.5 1.1180340051651) (0.5 1.1180340051651)))
  (define-values (D₀ I₀) (nearest-neighbors-kneighbors nn #:n-neighbors 1))
  (check-equal? (device-matrix->list* D₀) '((1.0) (1.0) (2.0) (1.0) (1.0) (2.0)))
  (check-equal? (device-matrix->list* I₀) '((1) (0) (0) (4) (3) (3)))
  (check-cuml-error
   'logic
   "nearest-neighbors-kneighbors: n-neighbors: expected at most 5 (the fitted rows less one, without X), got 6"
   (lambda () (nearest-neighbors-kneighbors nn #:n-neighbors 6))))

(test-gpu "the manual: the graph in both modes, and the mode refusal"
  (define nn (nearest-neighbors-fit (X) #:n-neighbors 2))
  (check-equal? (device-csr-matrix->list* (nearest-neighbors-kneighbors-graph nn (Q)))
                '((1.0 1.0 0.0 0.0 0.0 0.0) (0.0 0.0 0.0 1.0 1.0 0.0)))
  (check-equal?
   (device-csr-matrix->list* (nearest-neighbors-kneighbors-graph nn (Q) #:mode 'distance))
   '((0.5 1.1180340051651 0.0 0.0 0.0 0.0) (0.0 0.0 0.0 0.5 1.1180340051651 0.0)))
  (check-equal? (device-csr-matrix->list* (nearest-neighbors-kneighbors-graph nn #:n-neighbors 1))
                '((0.0 1.0 0.0 0.0 0.0 0.0) (1.0 0.0 0.0 0.0 0.0 0.0)
                                            (1.0 0.0 0.0 0.0 0.0 0.0)
                                            (0.0 0.0 0.0 0.0 1.0 0.0)
                                            (0.0 0.0 0.0 1.0 0.0 0.0)
                                            (0.0 0.0 0.0 1.0 0.0 0.0)))
  (check-cuml-error
   'logic
   "nearest-neighbors-kneighbors-graph: mode: expected 'connectivity or 'distance, got 'weights"
   (lambda () (nearest-neighbors-kneighbors-graph nn (Q) #:mode 'weights))))

(define radius-1.5 '((1.0 1.0 1.0 0.0 0.0 0.0) (0.0 0.0 0.0 1.0 1.0 1.0)))

(test-gpu "the manual: the estimator"
  (define-values (D* I*) (kneighbors (fit (nearest-neighbors #:n-neighbors 2) (X)) (Q)))
  (check-equal? (device-matrix->list* D*) '((0.5 1.1180340051651) (0.5 1.1180340051651)))
  (check-equal? (device-matrix->list* I*) '((0 1) (3 4)))
  (check-equal? (device-csr-matrix->list* (kneighbors-graph (fit (nearest-neighbors #:n-neighbors 2) (X))
                                                            (Q)))
                (device-csr-matrix->list* (nearest-neighbors-kneighbors-graph
                                           (nearest-neighbors-fit (X) #:n-neighbors 2)
                                           (Q))))
  (check-equal?
   (device-csr-matrix->list* (radius-neighbors-graph (fit (nearest-neighbors #:radius 1.5) (X)) (Q)))
   radius-1.5))

(test-gpu "the manual: the radius graph in both modes, self, and its refusals"
  (define nn (nearest-neighbors-fit (X) #:n-neighbors 2))
  (check-equal? (nearest-neighbors-result-fit-method nn) 'rbc)
  (check-equal? (device-csr-matrix->list* (nearest-neighbors-radius-neighbors-graph nn (Q) #:radius 1.5))
                radius-1.5)
  (check-equal? (device-csr-matrix->list*
                 (nearest-neighbors-radius-neighbors-graph nn (Q) #:radius 1.5 #:mode 'distance))
                '((0.5 1.1180340051651 1.5 0.0 0.0 0.0) (0.0 0.0 0.0 0.5 1.1180340051651 1.5)))
  (check-equal? (device-csr-matrix->list* (nearest-neighbors-radius-neighbors-graph nn #:radius 1.0))
                '((0.0 1.0 0.0 0.0 0.0 0.0) (1.0 0.0 0.0 0.0 0.0 0.0)
                                            (0.0 0.0 0.0 0.0 0.0 0.0)
                                            (0.0 0.0 0.0 0.0 1.0 0.0)
                                            (0.0 0.0 0.0 1.0 0.0 0.0)
                                            (0.0 0.0 0.0 0.0 0.0 0.0)))
  (check-cuml-error
   'logic
   "nearest-neighbors-radius-neighbors-graph: radius: expected a positive finite real, got 0"
   (lambda () (nearest-neighbors-radius-neighbors-graph nn (Q) #:radius 0)))
  (check-cuml-error
   'logic
   "nearest-neighbors-radius-neighbors-graph: metric: the radius graph searches 'euclidean only, got 'manhattan"
   (lambda ()
     (nearest-neighbors-radius-neighbors-graph (nearest-neighbors-fit (X) #:metric 'manhattan) (Q)))))
