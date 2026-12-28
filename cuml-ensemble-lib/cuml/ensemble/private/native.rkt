#lang racket/base

(require (only-in cuml/core exn:fail:cuml)
         (only-in cuml/core/private/native
                  cuml-family-call
                  cuml-family-library
                  cuml-family-libcuml-version
                  load-family)
         (only-in ffi/unsafe _cpointer _cpointer/null _fun _int _int32 _int64 _pointer _ptr _uint64)
         (only-in ffi/unsafe/alloc allocator deallocator)
         (only-in ffi/unsafe/define define-ffi-definer)
         (only-in ffi/unsafe/define/conventions convention:hyphen->underscore)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in raft/unsafe define-job))

(provide call/ensemble
         cuml-ensemble-bytes-create
         cuml-ensemble-bytes-free
         cuml-ensemble-bytes-length
         cuml-ensemble-bytes-read
         cuml-ensemble-bytes-write
         cuml-ensemble-forest-dump-job
         cuml-ensemble-forest-load-job
         cuml-ensemble-forest-predict-job
         cuml-ensemble-model-release-job
         libcuml-version)

(define-runtime-path native-libs-dir "../native-libs")

(define ensemble (load-family "ensemble" native-libs-dir))
(define library (cuml-family-library ensemble))
(define call/ensemble (cuml-family-call ensemble))
(define libcuml-version (cuml-family-libcuml-version ensemble))

(define-ffi-definer define-ensemble library #:make-c-id convention:hyphen->underscore)

(define _host-bytes (_cpointer 'cuml-ensemble-bytes))
(define _host-bytes/null (_cpointer/null 'cuml-ensemble-bytes))

(define-ensemble cuml-ensemble-bytes-free (_fun _host-bytes -> _int) #:wrap (deallocator))

(define-ensemble
 cuml-ensemble-bytes-create
 (_fun _int64 (out : (_ptr o _host-bytes/null)) -> (status : _int) -> (and (zero? status) out))
 #:wrap (allocator cuml-ensemble-bytes-free))

(define-ensemble cuml-ensemble-bytes-write (_fun _host-bytes _int64 _pointer _int64 -> _int))

(define-ensemble cuml-ensemble-bytes-read (_fun _host-bytes _int64 _pointer _int64 -> _int))

(define-ensemble
 cuml-ensemble-bytes-length
 (_fun _host-bytes (length : (_ptr o _int64)) -> (status : _int) -> (values status length)))

(define-job cuml-ensemble-forest-load-job
            library
            "cuml_ensemble_forest_load_job"
            (handle _uint64
                    deposit
                    (out _int32)
                    (out _int32)
                    (out _int64)
                    (out _int64)
                    (out _int64)
                    (out _int64)
                    (out _int64))
            #:exn exn:fail:cuml)

(define-job cuml-ensemble-forest-dump-job
            library
            "cuml_ensemble_forest_dump_job"
            (handle view _uint64)
            #:exn exn:fail:cuml)

(define-job cuml-ensemble-forest-predict-job
            library
            "cuml_ensemble_forest_predict_job"
            (handle view view deposit _int32)
            #:exn exn:fail:cuml)

(define-job cuml-ensemble-model-release-job
            library
            "cuml_ensemble_model_release_job"
            (handle view)
            #:exn exn:fail:cuml)
