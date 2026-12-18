#lang racket/base

(require (only-in cuml/svm svc-fit svc-multiclass-result-class-weight)
         (only-in racket/match match-define struct*)
         (only-in rackunit check-equal? test-case)
         (only-in "private/linear-data.rkt" law-case on-matrix)
         (only-in "private/python-env.rkt" floats->bits test-twin)
         (only-in "private/svm-multiclass-twin.rkt" check-class-weight-twins multiclass-fixtures)
         (only-in "private/svm-multiclass.rkt" law-blobs)
         (only-in "private/svm-twin-data.rkt" fixture svc-twin twin-answers))

(define (label-sets)
  (append (for/list ([k (in-list '(3 5))])
            (define-values (rows labels) (law-blobs k))
            (list rows labels))
          (for/list ([fx (in-list (multiclass-fixtures))])
            (match-define (struct* fixture ([rows rows] [labels labels])) fx)
            (list rows labels))))

(test-twin "'balanced weights match scikit-learn's compute_class_weight"
  (define sets (label-sets))
  (define answers
    (twin-answers svc-twin
                  (for/list ([s (in-list sets)])
                    (match-define (list _ labels) s)
                    (hasheq 'op "class-weight" 'y labels))))
  (for ([s (in-list sets)]
        [theirs (in-list answers)])
    (match-define (list rows labels) s)
    (test-case (format "~a rows" (length rows))
      (law-case "'balanced weights match scikit-learn's compute_class_weight"
        (check-equal?
         (floats->bits
          'float64
          (svc-multiclass-result-class-weight
           (svc-fit (on-matrix rows 'float64) labels #:kernel 'linear #:class-weight 'balanced)))
         (hash-ref theirs 'class_weight_bits))))))

(test-twin "binary class-weighted float32 fits are Python cuML's, bit for bit"
  (check-class-weight-twins 'float32))

(test-twin "binary class-weighted float64 fits are Python cuML's, bit for bit"
  (check-class-weight-twins 'float64))
