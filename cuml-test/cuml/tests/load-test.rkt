#lang racket/base

(require (only-in cuml) ;; noqa
         (only-in cuml/cluster kmeans-fit)
         (only-in cuml/cluster/private/native libcuml-version)
         (only-in cuml/decomposition pca-fit tsvd-fit)
         (only-in cuml/ensemble/private/native [libcuml-version ensemble-libcuml-version])
         (only-in cuml/linear-model linear-regression-fit)
         (only-in cuml/manifold spectral-embedding-fit spectral-embedding-fit-graph tsne-fit umap-fit)
         (only-in cuml/manifold/private/native [libcuml-version manifold-libcuml-version])
         (only-in cuml/preprocessing standard-scaler-fit)
         (only-in rackunit check-equal? check-false check-not-exn test-case)
         (only-in raft raft-version)
         (only-in "private/program.rkt" run-program))

(define (fresh-namespace)
  (define ns (make-base-namespace))
  (for ([shared (in-list '(raft raft/unsafe))])
    (namespace-attach-module (current-namespace) shared ns))
  ns)

(test-case "cuml and cuml/cluster load, and the cluster shim accepts raft's ABI tag"
  (for ([module (in-list '(cuml cuml/cluster))])
    (check-not-exn (lambda ()
                     (parameterize ([current-namespace (fresh-namespace)])
                       (dynamic-require module #f))))))

(test-case "the cluster shim was built against the RAPIDS release of raft"
  (check-equal? libcuml-version (raft-version)))

(test-case "the manifold shim was built against the cluster shim's libcuml"
  (check-equal? manifold-libcuml-version libcuml-version))

(test-case "the ensemble shim was built against the cluster shim's libcuml"
  (check-equal? ensemble-libcuml-version libcuml-version))

(test-case "cuml/core loads no family's native library"
  (parameterize ([current-namespace (fresh-namespace)])
    (dynamic-require 'cuml/core #f)
    (check-false (module-declared? 'cuml/cluster/private/native #f))))

(test-case "cuml re-exports cuml/cluster's k-means"
  (check-equal? (dynamic-require 'cuml 'kmeans-fit) kmeans-fit))

(test-case "cuml re-exports cuml/preprocessing's standard scaling"
  (check-equal? (dynamic-require 'cuml 'standard-scaler-fit) standard-scaler-fit))

(test-case "cuml/preprocessing maps its own shim, and neither the cluster shim nor libcuml"
  (check-equal? (run-program `(module m racket/base
                                (require cuml/preprocessing
                                         (only-in racket/file file->string))
                                (define maps (file->string "/proc/self/maps"))
                                (write (for/list ([library (in-list '("libcumlrkt_preprocessing.so"
                                                                      "libcumlrkt_cluster.so"
                                                                      "libcuml.so"))])
                                         (regexp-match? (regexp-quote library) maps)))))
                '(0 "(#t #f #f)" "")))

(test-case "cuml re-exports cuml/decomposition's principal component analysis"
  (check-equal? (dynamic-require 'cuml 'pca-fit) pca-fit))

(test-case "cuml re-exports cuml/decomposition's truncated SVD"
  (check-equal? (dynamic-require 'cuml 'tsvd-fit) tsvd-fit))

(test-case "cuml/decomposition maps its own shim, and not the cluster, metrics or preprocessing shims"
  (check-equal?
   (run-program `(module m racket/base
                   (require cuml/decomposition
                            (only-in racket/file file->string))
                   (define maps (file->string "/proc/self/maps"))
                   (write (for/list ([library (in-list '("libcumlrkt_decomposition.so"
                                                         "libcumlrkt_cluster.so"
                                                         "libcumlrkt_metrics.so"
                                                         "libcumlrkt_preprocessing.so"))])
                            (regexp-match? (regexp-quote library) maps)))))
   '(0 "(#t #f #f #f)" "")))

(test-case "cuml re-exports cuml/manifold's UMAP, t-SNE and spectral embedding"
  (check-equal? (dynamic-require 'cuml 'umap-fit) umap-fit)
  (check-equal? (dynamic-require 'cuml 'tsne-fit) tsne-fit)
  (check-equal? (dynamic-require 'cuml 'spectral-embedding-fit) spectral-embedding-fit)
  (check-equal? (dynamic-require 'cuml 'spectral-embedding-fit-graph) spectral-embedding-fit-graph))

(test-case "cuml/manifold maps its own shim, and no other family's"
  (check-equal?
   (run-program `(module m racket/base
                   (require cuml/manifold
                            (only-in racket/file file->string))
                   (define maps (file->string "/proc/self/maps"))
                   (write (for/list ([library (in-list '("libcumlrkt_manifold.so"
                                                         "libcumlrkt_cluster.so"
                                                         "libcumlrkt_decomposition.so"
                                                         "libcumlrkt_metrics.so"
                                                         "libcumlrkt_preprocessing.so"))])
                            (regexp-match? (regexp-quote library) maps)))))
   '(0 "(#t #f #f #f #f)" "")))

(test-case "cuml re-exports cuml/linear-model's linear regression"
  (check-equal? (dynamic-require 'cuml 'linear-regression-fit) linear-regression-fit))

(test-case "cuml/linear-model maps its own shim, and no other family's"
  (check-equal?
   (run-program `(module m racket/base
                   (require cuml/linear-model
                            (only-in racket/file file->string))
                   (define maps (file->string "/proc/self/maps"))
                   (write (for/list ([library (in-list '("libcumlrkt_linear_model.so"
                                                         "libcumlrkt_cluster.so"
                                                         "libcumlrkt_decomposition.so"
                                                         "libcumlrkt_manifold.so"
                                                         "libcumlrkt_metrics.so"
                                                         "libcumlrkt_preprocessing.so"))])
                            (regexp-match? (regexp-quote library) maps)))))
   '(0 "(#t #f #f #f #f #f)" "")))

(test-case "cuml/ensemble's loader maps its own shim, Treelite and nvForest, and no other family's shim"
  (check-equal? (run-program `(module m racket/base
                                (require cuml/ensemble/private/native
                                         (only-in racket/file file->string))
                                (define maps (file->string "/proc/self/maps"))
                                (write (for/list ([library (in-list '("libcumlrkt_ensemble.so"
                                                                      "libtreelite.so"
                                                                      "libnvforest.so"
                                                                      "libcumlrkt_cluster.so"
                                                                      "libcumlrkt_decomposition.so"
                                                                      "libcumlrkt_linear_model.so"
                                                                      "libcumlrkt_manifold.so"
                                                                      "libcumlrkt_metrics.so"
                                                                      "libcumlrkt_neighbors.so"
                                                                      "libcumlrkt_preprocessing.so"
                                                                      "libcumlrkt_svm.so"))])
                                         (regexp-match? (regexp-quote library) maps)))))
                '(0 "(#t #t #t #f #f #f #f #f #f #f #f)" "")))
