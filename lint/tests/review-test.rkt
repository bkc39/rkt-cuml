#lang racket/base

(require (only-in rackunit check-equal? test-case)
         (only-in "../private/modules.rkt" with-temporary-directory write-module))

(define (call-with-module-file forms proc #:under [under "lint"])
  (with-temporary-directory (root "review-~a")
                            (define file (build-path root under "module.rkt"))
                            (write-module file "#lang racket/base" forms)
                            (proc file)))

(define (problems-in forms #:under [under "lint"])
  (call-with-module-file forms
                         #:under under
                         (lambda (file)
                           (parameterize ([current-namespace (make-base-namespace)])
                             (map (dynamic-require 'review/problem 'problem-message)
                                  ((dynamic-require 'review/lint 'lint) file))))))

(define quoted-data '((provide form) (define form '(define-job deposit x))))

(define quasiquoted-data '((provide form) (define x 1) (define form `(define-job deposit ,x))))

(define unquotes-in-compound-data
  '((provide forms) (define x 1)
                    (define y 2)
                    (define z 3)
                    (define forms (list `#& ,x `#hash((a . ,y)) `#s(p ,z)))))

(define test-forms-with-same-names
  '((require (only-in raft/tests/private/gpu test-gpu)) (test-gpu "a"
                                                          (define y 1)
                                                          y)
                                                        (test-gpu "b"
                                                          (define y 2)
                                                          y)))

(define memory-and-model-tests-with-same-names
  '((require (only-in cuml/tests/private/model-probe test-model-probe)
             (only-in cuml/tests/private/process-memory test-process-memory))
    (test-process-memory "a"
      (define y 1)
      y)
    (test-process-memory "b"
      (define y 2)
      y)
    (test-model-probe "c" (define y 3) y)
    (test-model-probe "d" (define y 4) y)))

(define generics-with-optional-and-keyword-methods
  '((require racket/generic) (provide gen:shape
                                      shape?
                                      area
                                      scale)
                             (define-generics shape
                                              (area shape [units])
                                              (scale shape factor #:origin [origin])
                                              #:requires (area))))

(define constructor-renamed-struct
  '((provide point
             point?
             point-x
             point-y)
    (struct point (x y) #:constructor-name point* #:omit-define-syntaxes #:transparent)
    (define (point #:x [x 0] #:y [y 0])
      (point* x y))))

(define constructor-renamed-struct-with-syntaxes
  '((provide point
             point?
             point-x
             point-y)
    (struct point (x y) #:constructor-name point*)
    (define (point x y)
      (point* x y))))

(define who-definitions
  '((provide twice
             twice/who)
    (define-syntax-parse-rule (define/who . _)
      (void))
    (define/who (twice who x #:times [n 2]) (list who x n))))

(define who-definition-with-unused-local
  '((provide twice
             twice/who)
    (define-syntax-parse-rule (define/who . _)
      (void))
    (define/who (twice who x)
      (define unused 1)
      (list who x))))

(define page-helpers-and-their-blocks
  '((provide helpers
             helpers-block
             require-block
             required)
    (define-syntax-parse-rule (define-page-helpers name ...)
      (void))
    (define-page-helpers required require-block helpers helpers-block)))

(define splicing-syntax-class-used-in-a-pattern
  '((require (for-syntax racket/base
                         syntax/parse/pre))
    (provide m)
    (begin-for-syntax
      (define-splicing-syntax-class pair (pattern (~seq a b))))
    (define-syntax (m stx)
      (syntax-parse stx
        [(_ p:pair) #'(list p.a p.b)]))))

(test-case "a splicing syntax class is a syntax class: its uses are inside patterns"
  (check-equal? (problems-in splicing-syntax-class-used-in-a-pattern) '()))

(test-case "define-generics binds each method, whatever its arguments"
  (check-equal? (problems-in generics-with-optional-and-keyword-methods) '()))

(test-case "a struct whose syntaxes are omitted binds its constructor name, not its own"
  (check-equal? (problems-in constructor-renamed-struct) '()))

(test-case "a struct that keeps its syntaxes still binds its own name"
  (check-equal? (problems-in constructor-renamed-struct-with-syntaxes)
                '("identifier 'point' is already defined")))

(test-case "define-page-helpers binds each of its names"
  (check-equal? (problems-in page-helpers-and-their-blocks) '()))

(test-case "define/who binds the name and its /who form"
  (check-equal? (problems-in who-definitions) '()))

(test-case "a define/who body is reviewed as the /who form's"
  (check-equal? (problems-in who-definition-with-unused-local)
                '("identifier 'unused' is never used")))

(test-case "quoted data is not read as code"
  (check-equal? (problems-in quoted-data) '()))

(test-case "quasiquoted data is read only at its unquotes"
  (check-equal? (problems-in quasiquoted-data) '()))

(test-case "an unquote inside a quasiquoted box, hash value or prefab field is a use"
  (check-equal? (problems-in unquotes-in-compound-data) '()))

(test-case "each test form's body is a scope of its own"
  (check-equal? (problems-in test-forms-with-same-names) '())
  (check-equal? (problems-in memory-and-model-tests-with-same-names) '()))

(define exported-who-procedure
  '((provide twice) (define (twice who x)
                      (list who x))))

(define renamed-exported-who-procedure
  '((provide (rename-out [twice double])) (define (twice who x)
                                            (list who x))))

(define private-relay
  '((provide twice) (define (helper who x)
                      (list who x))
                    (define (twice x)
                      (helper 'twice x))))

(define hyperparameter-table
  '((provide widget-params) (define (base-size)
                              3)
                            (define-hyperparameters widget-params
                              [size (base-size)]
                              [scale (* 2 size)]
                              [shade 'plain #:fixed])))

(define who-definition-with-a-table
  '((provide paint) (define-hyperparameters widget-params
                      [size 3]
                      [shade 'plain])
                    (define/who (paint who X #:hyperparameters widget-params #:ignoring (shade))
                      (list who X size))))

(define estimator-definition
  '((provide widget
             widget?
             widget-model)
    (define (widget-fit/who who X)
      (list who X))
    (define-estimator widget
      #:hyperparameters widget-params
      #:fit widget-fit/who
      #:labels values
      #:settings ())))

(define predictor-definition
  '((provide gauge
             gauge?
             gauge-model)
    (define (gauge-fit/who who X y)
      (list who X y))
    (define (gauge-predict/who who model X)
      (list who model X))
    (define-predictor gauge
      #:hyperparameters gauge-params
      #:fit gauge-fit/who
      #:predict gauge-predict/who)))

(define cd-result-definition
  '((provide (struct-out gauge-result)
             gauge-predict
             gauge-predict/who)
    (define-cd-result gauge-result gauge-predict)))

(define label-jobs-definition
  '((provide current-label-classes-job
             family-label-jobs)
    (define (classes-job . args)
      args)
    (define (encode-job . args)
      args)
    (define-label-jobs family-label-jobs current-label-classes-job classes-job encode-job)))

(define titles-with-spec-ids
  '((require (only-in rackunit check-true test-case)
             (only-in raft/tests/private/gpu test-gpu)
             (only-in "python-env.rkt" test-python test-twin)
             (only-in "svm-oracle.rkt" test-gpu-part))
    (test-case "a fit repeats (S3)"
      (check-true #t))
    (test-gpu-part "the referee holds (R1)" #:part 1 #:of 2
      (check-true #t))
    (test-gpu "a constant column gets coef 0 (S3, H1)"
      (check-true #t))
    (test-twin "the fit is Python's bit for bit (T1, F12)"
      (check-true #t))
    (test-python "params_of reads the defaults (A2)"
      (check-true #t))
    (test-case "a title may end in a parenthesis (bitwise)"
      (check-true #t))
    (test-case "fits at the default tol (L4-f)"
      (check-true #t))
    (test-case "refused with its message (#23)"
      (check-true #t))
    (test-case "the laws hold (T1–T4)"
      (check-true #t))
    (test-case "a fit repeats (S3)."
      (check-true #t))
    (test-case "bit for bit (T1 and F12)"
      (check-true #t))
    (test-case "R2: raw breast-cancer is refused"
      (check-true #t))
    (test-case "l1-ratio 0 is the ridge fit (L2)"
      (check-true #t))
    (test-case "the penalty is the l1 norm (L1)"
      (check-true #t))
    (test-case "r2: a title may start with a lower-case word and a colon"
      (check-true #t))))

(define helper-used-in-a-template
  '((require (for-syntax racket/base)) (provide m)
                                       (define (helper x)
                                         x)
                                       (define-syntax-parse-rule (m x:expr)
                                         #:with y #'x
                                         (helper y))))

(test-case "a test title that carries a spec id is refused"
  (check-equal?
   (sort (problems-in titles-with-spec-ids) string<?)
   '("the test title \"R2: raw breast-cancer is refused\" carries a spec id: say the law, and keep ids in plans"
     "the test title \"a constant column gets coef 0 (S3, H1)\" carries a spec id: say the law, and keep ids in plans"
     "the test title \"a fit repeats (S3)\" carries a spec id: say the law, and keep ids in plans"
     "the test title \"a fit repeats (S3).\" carries a spec id: say the law, and keep ids in plans"
     "the test title \"bit for bit (T1 and F12)\" carries a spec id: say the law, and keep ids in plans"
     "the test title \"fits at the default tol (L4-f)\" carries a spec id: say the law, and keep ids in plans"
     "the test title \"params_of reads the defaults (A2)\" carries a spec id: say the law, and keep ids in plans"
     "the test title \"refused with its message (#23)\" carries a spec id: say the law, and keep ids in plans"
     "the test title \"the fit is Python's bit for bit (T1, F12)\" carries a spec id: say the law, and keep ids in plans"
     "the test title \"the laws hold (T1–T4)\" carries a spec id: say the law, and keep ids in plans"
     "the test title \"the referee holds (R1)\" carries a spec id: say the law, and keep ids in plans")))

(test-case "an exported procedure that takes who first is defined with define/who"
  (check-equal? (problems-in exported-who-procedure)
                '("twice takes who first and is exported: define it with define/who"))
  (check-equal? (problems-in renamed-exported-who-procedure)
                '("twice takes who first and is exported: define it with define/who")))

(test-case "an exported who-first procedure is a define/who in every package, cuml-core-lib included"
  (for ([under (list "cuml-core-lib/cuml/core/private" "cuml-cluster-lib/cuml/cluster/private")])
    (check-equal? (problems-in exported-who-procedure #:under under)
                  '("twice takes who first and is exported: define it with define/who")
                  under)))

(test-case "a private relay that takes who is not an entry point"
  (check-equal? (problems-in private-relay) '()))

(test-case "define-hyperparameters binds the table and reviews its defaults"
  (check-equal? (problems-in hyperparameter-table) '()))

(test-case "a define/who table is a use, and its keys are not formals"
  (check-equal? (problems-in who-definition-with-a-table) '()))

(test-case "define-estimator binds the constructor, the predicate and the model accessor"
  (check-equal? (problems-in estimator-definition) '()))

(test-case "define-predictor binds the constructor, the predicate and the model accessor"
  (check-equal? (problems-in predictor-definition) '()))

(test-case "define-cd-result binds the result struct, the predict and its who form"
  (check-equal? (problems-in cd-result-definition) '()))

(test-case "define-label-jobs binds the family's jobs and its classes-job parameter"
  (check-equal? (problems-in label-jobs-definition) '()))

(test-case "a binding used only in a macro's template is used"
  (check-equal? (problems-in helper-used-in-a-template) '()))

(define hand-written-who-pair
  '((provide twice) (define (twice/who who x)
                      (list who x))
                    (define (twice x)
                      (twice/who 'twice x))))

(test-case "a procedure that only relays to its /who form is a define/who"
  (check-equal? (problems-in hand-written-who-pair)
                '("twice only relays to twice/who: define both with define/who")))

(define wrapper-that-prepares
  '((provide f) (define (f/who who x)
                  (list who x))
                (define (prep x)
                  x)
                (define (f x)
                  (f/who 'f (prep x)))))

(define who-procedure-under-all-defined-out
  '((provide (all-defined-out)) (define (twice who x)
                                  (list who x))))

(define who-procedure-under-prefix-out
  '((provide (prefix-out my: twice)
             thrice)
    (define (twice who x)
      (list who x))
    (define (thrice x)
      (twice 'thrice x))))

(define who-procedure-under-except-out
  '((provide (except-out (all-defined-out) thrice)) (define (twice who x)
                                                      (list who x))
                                                    (define (thrice who x)
                                                      (twice who x))
                                                    (thrice 'thrice 1)))

(define who-procedure-under-combine-out
  '((provide (combine-out twice)) (define (twice who x)
                                    (list who x))
                                  (twice 'twice 1)))

(test-case "a wrapper that passes other arguments than its formals is not a relay"
  (check-equal? (problems-in wrapper-that-prepares) '()))

(test-case "all-defined-out and prefix-out export a procedure that takes who"
  (check-equal? (problems-in who-procedure-under-all-defined-out)
                '("twice takes who first and is exported: define it with define/who"))
  (check-equal? (problems-in who-procedure-under-prefix-out)
                '("twice takes who first and is exported: define it with define/who")))

(define parameterized-syntax-class
  '((require (for-syntax racket/base
                         syntax/parse/pre)
             syntax/parse/define)
    (provide m)
    (begin-for-syntax
      (define (small? n limit)
        (< (syntax-e n) limit))
      (define-splicing-syntax-class (below limit)
                                    (pattern (~seq n:nat)
                                      #:when (small? #'n limit))))
    (define-syntax-parse-rule (m (~var n (below 3)))
      n)))

(test-case "a splicing syntax class with parameters is bound like one without"
  (check-equal? (problems-in parameterized-syntax-class) '()))

(test-case "L-5: except-out exports its first spec's names less the rest's"
  (check-equal? (problems-in who-procedure-under-except-out)
                '("twice takes who first and is exported: define it with define/who")))

(test-case "L-5: combine-out exports every spec's names"
  (check-equal? (problems-in who-procedure-under-combine-out)
                '("twice takes who first and is exported: define it with define/who")))

(test-case "a facade re-exports its only-in imports with all-from-out"
  (check-equal?
   (problems-in '((require (only-in racket/list first second)) (provide (all-from-out racket/list))))
   '())
  (check-equal? (problems-in '((require (only-in racket/list first)) (provide first)))
                '("identifier 'first' provided but not defined")))
