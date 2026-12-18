#lang racket/base

(require (only-in cuml/svm/private/multiclass first-maxima ovo-scores)
         (only-in math/flonum flnext flprev flvector->list list->flvector)
         (only-in racket/list append*)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? test-case)
         (only-in "private/linear-data.rkt" law-case)
         (only-in "private/python-env.rkt" floats->bits test-twin)
         (only-in "private/svm-multiclass.rkt" first-argmax ovr-decision-referee)
         (only-in "private/svm-twin-data.rkt" svc-twin twin-answers))

(define (rows-of k m f)
  (define p (quotient (* k (sub1 k)) 2))
  (for/list ([r (in-range m)])
    (for/list ([e (in-range p)])
      (f r e))))

(define matrices
  (list (list "all zero" 3 (rows-of 3 2 (lambda (_r _e) 0.0)))
        (list "signed zeros" 3 '((0.0 -0.0 0.0) (-0.0 -0.0 -0.0) (-0.0 0.0 -0.0)))
        (list "a cyclic tie, equal confidence" 3 '((1.0 -1.0 1.0) (-1.0 1.0 -1.0)))
        (list "a cyclic tie, unequal confidence" 3 '((1.0 -0.5 2.0) (-2.0 0.5 -1.0)))
        (list "huge" 3 '((1e30 -1e30 1e30) (-1e30 -1e30 1e30)))
        (list "one ulp from zero and one"
              3
              (list (list (flnext 0.0) (flprev 0.0) (flnext 1.0))
                    (list (flprev 1.0) 1.0 (flprev 0.0))))
        (list "four classes" 4 (rows-of 4 5 (lambda (r e) (- (* 0.37 (+ r 1) (- e 2.5)) 0.25))))
        (list "ten classes" 10 (rows-of 10 7 (lambda (r e) (* (if (odd? (+ r e)) -1.0 1.0) (/ (+ 1.0 e) (+ 3.0 r))))))))

(define (columns rows)
  (apply map list rows))

(test-twin "the vote and its tie-break are scikit-learn's"
  (define answers
    (twin-answers svc-twin
                  (for/list ([row (in-list matrices)])
                    (match-define (list _ k D) row)
                    (hasheq 'op "ovr-decision" 'k k 'm (length D) 'D (floats->bits 'float64 (append* D))))))
  (for ([row (in-list matrices)]
        [theirs (in-list answers)])
    (match-define (list name k D) row)
    (test-case name
      (define scores (ovo-scores (map list->flvector (columns D)) k))
      (define referee (ovr-decision-referee (columns D) k))
      (law-case "the vote and its tie-break are scikit-learn's"
        (check-equal? (floats->bits 'float64 (append* (map flvector->list scores)))
                      (hash-ref theirs 'decision_bits))
        (check-equal? (floats->bits 'float64 (append* referee)) (hash-ref theirs 'decision_bits))
        (check-equal? (first-maxima scores) (hash-ref theirs 'predict))
        (check-equal? (map first-argmax referee) (hash-ref theirs 'predict))))))
