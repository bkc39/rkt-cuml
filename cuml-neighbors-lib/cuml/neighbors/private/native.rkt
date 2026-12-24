#lang racket/base

(require (only-in cuml/core exn:fail:cuml)
         (only-in cuml/core/private/native
                  cuml-family-libcuml-version
                  cuml-family-library
                  load-family)
         (only-in ffi/unsafe _double _int32 _int64)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in raft/unsafe define-job))

(provide cuml-neighbors-fit-job
         cuml-neighbors-kneighbors-job
         cuml-neighbors-model-release-job
         cuml-neighbors-radius-graph-job
         libcuml-version)

(define-runtime-path native-libs-dir "../native-libs")

(define neighbors (load-family "neighbors" native-libs-dir))
(define library (cuml-family-library neighbors))
(define libcuml-version (cuml-family-libcuml-version neighbors))

(define-job
 cuml-neighbors-fit-job
 library
 "cuml_neighbors_fit_job"
 (handle view deposit deposit _int32 _double _int32 _int32 _int32 _int32 _int32 (out _int64))
 #:exn exn:fail:cuml)

(define-job cuml-neighbors-kneighbors-job
            library
            "cuml_neighbors_kneighbors_job"
            (handle view view view deposit _int32 _int32 _double _int32 _int32)
            #:exn exn:fail:cuml)

(define-job cuml-neighbors-radius-graph-job
            library
            "cuml_neighbors_radius_graph_job"
            (handle view view view deposit _int32 _double _int32 _int32)
            #:exn exn:fail:cuml)

(define-job cuml-neighbors-model-release-job
            library
            "cuml_neighbors_model_release_job"
            (handle view)
            #:exn exn:fail:cuml)
