#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/list append-map group-by)
                     (only-in racket/match match-define)
                     (only-in racket/syntax format-id)
                     syntax/parse/pre)
         (only-in cuml/core/private/define-who define-checked)
         (only-in cuml/core/private/hyperparameters absent given-hash key->keyword proc-name table-id)
         (only-in cuml/core/private/label-codes label-codes/who)
         (only-in cuml/core/private/logic-error logic-error)
         (only-in cuml/estimator
                  gen:classifier
                  gen:clusterer
                  gen:estimator
                  gen:neighbors
                  gen:predictor
                  gen:scorer
                  gen:transformer)
         (only-in cuml/metrics/private/metrics accuracy-score/who r2-score/who)
         (only-in racket/string string-append*)
         (only-in raft current-device-resources)
         (only-in syntax/parse/define define-syntax-parse-rule))

(provide accuracy-scorer
         define-estimator
         define-predictor
         params->string)

(define ((r2-scorer predict/who) who
                                 result
                                 X
                                 y
                                 #:sample-weight [sample-weight #f]
                                 #:resources [resources (current-device-resources)])
  (r2-score/who who
                y
                (predict/who who result X #:resources resources)
                #:sample-weight sample-weight
                #:resources resources))

(define ((accuracy-scorer predict/who) who
                                       result
                                       X
                                       y
                                       #:sample-weight [sample-weight #f]
                                       #:resources [resources (current-device-resources)])
  (accuracy-score/who
   who
   (label-codes/who who result y resources)
   (label-codes/who who result (predict/who who result X #:resources resources) resources)
   #:sample-weight sample-weight
   #:resources resources))

(define (params->string name keys hyperparameters defaults setting-names settings fitted?)
  (define shown
    (append (for/list ([key (in-list keys)]
                       #:unless (equal? (hash-ref hyperparameters key) (hash-ref defaults key)))
              (format " #:~a ~v" key (hash-ref hyperparameters key)))
            (for/list ([setting (in-list setting-names)]
                       #:when (hash-ref settings setting))
              (format " #:~a ~v" setting (hash-ref settings setting)))))
  (format "#<~a~a~a>" name (if fitted? " fitted" "") (string-append* shown)))

(define (symbol->keyword name)
  (string->keyword (symbol->string name)))

(define (setting-arguments settings)
  (for/list ([(setting value) (in-hash settings)]
             #:when value)
    (cons (symbol->keyword setting) value)))

(define (keyword-call proc positional named)
  (define sorted (sort named keyword<? #:key car))
  (keyword-apply proc (map car sorted) (map cdr sorted) positional))

(define (refuse-weight who owner sample-weight)
  (cond
    [sample-weight (logic-error "~a: ~a takes no sample-weight" who owner)]
    [else absent]))

(define (with-y proc owner y needs-y?)
  (cond
    [needs-y?
     (make-keyword-procedure
      (lambda (keywords keyword-values who . positional)
        (keyword-apply proc
                       keywords
                       keyword-values
                       who
                       (append positional (list (or y (logic-error "~a: ~a needs y" who owner)))))))]
    [else proc]))

(define supplying
  (make-keyword-procedure
   (lambda (supplied-keywords supplied-values proc)
     (make-keyword-procedure (lambda (keywords keyword-values . positional)
                               (keyword-call proc
                                             positional
                                             (append (map cons supplied-keywords supplied-values)
                                                     (map cons keywords keyword-values))))))))

(define (call-fit proc who owner X y hyperparameters settings weighted? sample-weight)
  (define named
    (append (list (cons '#:params hyperparameters))
            (cond
              [(eq? y absent) '()]
              [else (list (cons '#:y y))])
            (setting-arguments settings)))
  (cond
    [weighted? (keyword-call proc (list who X) (cons (cons '#:sample-weight sample-weight) named))]
    [else
     (refuse-weight who owner sample-weight)
     (keyword-call proc (list who X) named)]))

(define (call-applied proc who argument X settings [sample-weight absent])
  (define named (setting-arguments settings))
  (keyword-call proc
                (list who argument X)
                (cond
                  [(eq? sample-weight absent) named]
                  [else (cons (cons '#:sample-weight sample-weight) named)])))

(begin-for-syntax
  (define-syntax-class applied
    #:attributes (generic kind [method 1])
    #:datum-literals (decision-function fit-transform
                                        inverse-transform
                                        kneighbors
                                        kneighbors-graph
                                        predict
                                        predict-log-proba
                                        predict-proba
                                        radius-neighbors-graph
                                        score
                                        transform)
    (pattern [predict proc:expr]
      #:attr kind #f
      #:with generic #'gen:predictor
      #:with (method ...) #'((define (predict e X)
                               (on-model proc 'predict e X))))
    (pattern [(~and name (~or* predict-proba predict-log-proba decision-function)) proc:expr]
      #:attr kind #f
      #:with generic #'gen:classifier
      #:with method-name (datum->syntax #'generic (syntax-e #'name))
      #:with (method ...) #'((define (method-name e X)
                               (on-model proc 'name e X))))
    (pattern [transform proc:expr (~optional (~seq #:fit-transform result->matrix:expr))]
      #:attr kind 'transform
      #:with generic #'gen:transformer
      #:with fit-transformed (cond
                               [(attribute result->matrix)
                                #'(result->matrix (argument-of (fitted 'fit-transform e X y w)))]
                               [else #'(on-fit proc 'fit-transform e X y w)])
      #:with (method ...) #'((define (transform e X)
                               (on-model proc 'transform e X))
                             (define (fit-transform e X [y #f] #:sample-weight [w #f])
                               fit-transformed)))
    (pattern [fit-transform result->matrix:expr]
      #:attr kind 'fit-transform
      #:with generic #'gen:transformer
      #:with (method ...) #'((define (transform _e _X)
                               (no-transform 'transform))
                             (define (fit-transform e X [y #f] #:sample-weight [w #f])
                               (result->matrix (argument-of (fitted 'fit-transform e X y w))))))
    (pattern [inverse-transform proc:expr]
      #:attr kind #f
      #:with generic #'gen:transformer
      #:with (method ...) #'((define (inverse-transform e X)
                               (on-model proc 'inverse-transform e X))))
    (pattern [kneighbors proc:expr]
      #:attr kind #f
      #:with generic #'gen:neighbors
      #:with (method ...) #'((define (kneighbors e [X #f] #:n-neighbors [k #f])
                               (on-model (supplying proc #:n-neighbors k) 'kneighbors e X))))
    (pattern [kneighbors-graph proc:expr]
      #:attr kind #f
      #:with generic #'gen:neighbors
      #:with
      (method ...)
      #'((define (kneighbors-graph e [X #f] #:n-neighbors [k #f] #:mode [mode 'connectivity])
           (on-model (supplying proc #:mode mode #:n-neighbors k) 'kneighbors-graph e X))))
    (pattern [radius-neighbors-graph proc:expr]
      #:attr kind #f
      #:with generic #'gen:neighbors
      #:with
      (method ...)
      #'((define (radius-neighbors-graph e [X #f] #:radius [radius #f] #:mode [mode 'connectivity])
           (on-model (supplying proc #:mode mode #:radius radius) 'radius-neighbors-graph e X))))
    (pattern [score proc:expr (~optional (~and weighted #:sample-weight))]
      #:attr kind #f
      #:attr weight (and (attribute weighted) #'w)
      #:with generic #'gen:scorer
      #:with (method ...) #'((define (score e X [y #f] #:sample-weight [w #f])
                               (on-score proc e X y (~? weight (unweighted 'score w)))))))

  (define (grouped generics methods)
    (for/list ([group (in-list (group-by car (map cons generics methods) free-identifier=?))])
      (match-define (cons (cons generic _) _) group)
      (cons generic (append-map cdr group))))

  (define-splicing-syntax-class method-clause
                                #:attributes ([clause 1])
                                (pattern (~seq #:methods generic:id methods)
                                  #:with (clause ...) #'(#:methods generic methods)))

  (define-syntax-class (setting-name keys)
    #:description "a setting"
    (pattern name:id
      #:fail-when
      (memq (syntax-e #'name) (cons 'params keys))
      (format "the setting ~a is also a hyperparameter or #:params" (syntax-e #'name)))))

(define-syntax-parse-rule (define-estimator name:id
                            #:hyperparameters table:table-id
                            #:fit fit/who:id
                            (~optional (~seq #:labels labels:expr))
                            (~optional (~or* (~seq (~or* (~seq #:supervised #:needs-y)
                                                         (~seq #:needs-y #:supervised))
                                                   (~fail "#:needs-y and #:supervised are exclusive"))
                                             (~and supervised #:supervised)
                                             (~and needs-y #:needs-y)))
                            #:settings ((~var setting (setting-name (attribute table.keys))) ...)
                            (~optional (~and no-weight #:no-sample-weight))
                            (~optional (~seq #:apply model->argument:expr entry:applied ...+)
                                       #:defaults ([(entry.generic 1) '()] [(entry.kind 1) '()]
                                                                           [(entry.method 2) '()]))
                            extra:method-clause ...)
  #:fail-when
  (and (memq 'fit-transform (attribute entry.kind)) (memq 'transform (attribute entry.kind)) #'name)
  "fit-transform without transform cannot be given with transform"
  #:with name* (format-id #'name "~a*" #'name)
  #:with (field ...) (for/list ([field (in-list '(hyperparameters settings model))])
                       (datum->syntax #'name field #'name))
  #:with (hyperparameters-of settings-of
                             model-of) (for/list ([field (in-list (syntax->datum #'(field ...)))])
                                         (format-id #'name "~a-~a" #'name field))
  #:with (key ...) (generate-temporaries (attribute table.keys))
  #:with (key-name ...) (attribute table.keys)
  #:with (keyword ...) (map key->keyword (attribute table.keys))
  #:with (setting-keyword ...) (map key->keyword (syntax->datum #'(setting ...)))
  #:with ((generic method ...) ...) (grouped (attribute entry.generic) (attribute entry.method))
  #:with given-y (cond
                   [(attribute supervised) #'y]
                   [else #'absent])
  #:with needs-y? (cond
                    [(attribute needs-y) #'#t]
                    [else #'#f])
  #:with weighted? (cond
                     [(attribute no-weight) #'#f]
                     [else #'#t])
  (begin
    (define argument-of (~? model->argument values))
    (define (fitted who e X y sample-weight)
      (call-fit (with-y fit/who 'name y needs-y?)
                who
                'name
                X
                given-y
                (hyperparameters-of e)
                (settings-of e)
                weighted?
                sample-weight))
    (define (on-model proc who e X [sample-weight absent])
      (call-applied proc
                    who
                    (argument-of (or (model-of e) (logic-error "~a: ~a is not fitted" who 'name)))
                    X
                    (settings-of e)
                    sample-weight))
    (define (on-score proc e X y sample-weight)
      (on-model (with-y proc 'name y needs-y?) 'score e X sample-weight))
    (define (on-fit proc who e X y sample-weight)
      (call-applied proc who (argument-of (fitted who e X y sample-weight)) X (settings-of e)))
    (define (unweighted who sample-weight)
      (refuse-weight who 'name sample-weight))
    (define (no-transform who)
      (logic-error "~a: ~a has no transform; use fit-transform" who 'name))
    (struct name (field ...)
      #:constructor-name name*
      #:omit-define-syntaxes
      #:methods gen:estimator
      [(define (fit e X [y #f] #:sample-weight [w #f])
         (name* (hyperparameters-of e) (settings-of e) (fitted 'fit e X y w)))
       (define (fitted? e)
         (and (model-of e) #t))
       (define (estimator-params e)
         (hyperparameters-of e))
       (define (estimator-set-params e changes)
         (name* (table.update 'estimator-set-params 'name (hyperparameters-of e) changes)
                (settings-of e)
                #f))]
      (~? (~@ #:methods gen:clusterer
              [(define (fit-predict e X [y #f] #:sample-weight [w #f])
                 (labels (fitted 'fit-predict e X y w)))]))
      (~@ #:methods generic [method ...]) ...
      extra.clause ...
      ...
      #:methods gen:equal+hash
      [(define (equal-proc a b recur)
         (and (recur (hyperparameters-of a) (hyperparameters-of b))
              (recur (settings-of a) (settings-of b))
              (eq? (model-of a) (model-of b))))
       (define (hash-proc e recur)
         (+ (recur (hyperparameters-of e)) (recur (settings-of e)) (eq-hash-code (model-of e))))
       (define (hash2-proc e recur)
         (+ (recur (hyperparameters-of e)) (recur (settings-of e))))]
      #:methods gen:custom-write
      [(define (write-proc e port _mode)
         (write-string (params->string 'name
                                       '(key-name ...)
                                       (hyperparameters-of e)
                                       (table.defaults (hyperparameters-of e))
                                       '(setting ...)
                                       (settings-of e)
                                       (model-of e))
                       port))])
    (define-checked
     name
     (keyword ... setting-keyword ...)
     (define (name [params #f] (~@ keyword [key absent]) ... (~@ setting-keyword [setting #f]) ...)
       (name* (table.resolve 'name 'name params (given-hash '(key-name ...) (list key ...)))
              (hasheq (~@ 'setting setting) ...)
              #f)))))

(define-syntax-parse-rule (define-predictor name:id
                            #:hyperparameters table:id
                            #:fit fit/who:id
                            #:predict predict/who:id
                            (~alt (~optional (~seq #:scorer scorer:id) #:name "#:scorer")
                                  (~optional (~seq #:predict-proba proba/who:id)
                                             #:name "#:predict-proba")
                                  (~optional (~seq #:predict-log-proba log-proba/who:id)
                                             #:name "#:predict-log-proba")
                                  (~optional (~seq #:decision-function decision/who:id)
                                             #:name "#:decision-function")
                                  (~optional (~and no-weight #:no-sample-weight)
                                             #:name "#:no-sample-weight")) ...)
  (define-estimator name
    #:hyperparameters table
    #:fit fit/who
    #:needs-y
    #:settings (resources)
    (~? no-weight)
    #:apply values
    [predict predict/who]
    (~? [predict-proba proba/who])
    (~? [predict-log-proba log-proba/who])
    (~? [decision-function decision/who])
    [score ((~? scorer r2-scorer) predict/who) #:sample-weight]))
