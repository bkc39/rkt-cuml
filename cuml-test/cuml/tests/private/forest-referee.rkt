#lang racket/base

(require (only-in racket/list append-map)
         (only-in racket/match match match-define)
         (only-in racket/port with-output-to-bytes))

(provide (struct-out category-split)
         (struct-out host-forest)
         (struct-out split)
         bytes->host-forest
         host-forest->bytes
         make-host-forest
         op-codes
         repeated-forest-bytes
         with-header
         with-tree-field)

;; header and each tree map every field of the format to its value, so a test
;; can write a field that no library would.
(struct host-forest (header trees) #:transparent)

;; A leaf is a number, or a list of them. missing and in name the side that a
;; NaN and a listed category take.
(struct split (feature op threshold missing left right) #:transparent)
(struct category-split (feature categories in missing left right) #:transparent)

(define header-schema
  '((major i32) (minor i32)
                (patch i32)
                (threshold-type u8)
                (leaf-type u8)
                (n-trees u64)
                (n-features i32)
                (task u8)
                (averages u8)
                (n-targets i32)
                (num-class (i32))
                (leaf-shape (i32))
                (target-id (i32))
                (class-id (i32))
                (postprocessor text)
                (sigmoid-alpha f32)
                (ratio-c f32)
                (base-scores (f64))
                (attributes text)
                (n-optional i32)))

(define tree-schema
  '((n-nodes i32) (categorical u8)
                  (type (i8))
                  (left (i32))
                  (right (i32))
                  (feature (i32))
                  (default-left (u8))
                  (leaf-value (real))
                  (threshold (real))
                  (op (i8))
                  (category-right (u8))
                  (leaf-vector (real))
                  (leaf-vector-begin (u64))
                  (leaf-vector-end (u64))
                  (categories (u32))
                  (category-begin (u64))
                  (category-end (u64))
                  (data-count (u64))
                  (data-count-present (u8))
                  (sum-hess (f64))
                  (sum-hess-present (u8))
                  (gain (f64))
                  (gain-present (u8))
                  (n-optional-per-tree i32)
                  (n-optional-per-node i32)))

(define tasks
  (hasheq 'binary-classifier 0 'regressor 1 'classifier 2 'learning-to-rank 3 'isolation-forest 4))
(define type-codes (hasheq 'float32 2 'float64 3))
(define op-codes (hasheq '< 2 '<= 3 '> 4 '>= 5))

(define (size-of type)
  (case type
    [(u8 i8) 1]
    [(i32 u32 f32) 4]
    [else 8]))

(define (scalar->bytes type v)
  (case type
    [(u8) (bytes v)]
    [(i8)
     (bytes (if (negative? v)
                (+ v 256)
                v))]
    [(f32 f64) (real->floating-point-bytes v (size-of type) #f)]
    [else (integer->integer-bytes v (size-of type) (and (memq type '(i32 i64)) #t) #f)]))

(define (bytes->scalar type bs)
  (case type
    [(u8) (bytes-ref bs 0)]
    [(i8)
     (define v (bytes-ref bs 0))
     (if (> v 127)
         (- v 256)
         v)]
    [(f32 f64) (floating-point-bytes->real bs #f)]
    [else (integer-bytes->integer bs (and (memq type '(i32 i64)) #t) #f)]))

(define ((real-as real) type)
  (if (eq? type 'real) real type))

(define (write-fields fields schema real)
  (define resolve (real-as real))
  (for ([entry (in-list schema)])
    (match-define (list name type) entry)
    (define v (hash-ref fields name))
    (match type
      ['text
       (write-bytes (scalar->bytes 'u64 (string-length v)))
       (write-string v)]
      [(list element)
       (write-bytes (scalar->bytes 'u64 (length v)))
       (for ([e (in-list v)])
         (write-bytes (scalar->bytes (resolve element) e)))]
      [_ (write-bytes (scalar->bytes type v))])))

(define (real-type fields)
  (if (= (hash-ref fields 'threshold-type) (hash-ref type-codes 'float32)) 'f32 'f64))

(define (header->bytes header)
  (with-output-to-bytes (lambda () (write-fields header header-schema (real-type header)))))

(define (tree->bytes header tree)
  (with-output-to-bytes (lambda () (write-fields tree tree-schema (real-type header)))))

(define (host-forest->bytes f)
  (match-define (host-forest header trees) f)
  (apply bytes-append (header->bytes header) (map (lambda (t) (tree->bytes header t)) trees)))

(define (read-fields in schema real)
  (define resolve (real-as real))
  (define (next type)
    (bytes->scalar type (read-bytes (size-of type) in)))
  (for/hasheq ([entry (in-list schema)])
    (match-define (list name type) entry)
    (values name
            (match type
              ['text (bytes->string/utf-8 (read-bytes (next 'u64) in))]
              [(list element)
               (define n (next 'u64))
               (for/list ([_ (in-range n)])
                 (next (resolve element)))]
              [_ (next type)]))))

(define (bytes->host-forest bs)
  (define in (open-input-bytes bs))
  (define header (read-fields in header-schema #f))
  (define trees
    (for/list ([_ (in-range (hash-ref header 'n-trees))])
      (read-fields in tree-schema (real-type header))))
  (unless (eof-object? (peek-byte in))
    (error 'bytes->host-forest "bytes follow the last tree"))
  (host-forest header trees))

;; The forest of f's first tree, n times over, without building n trees.
(define (repeated-forest-bytes f n)
  (match-define (host-forest header (cons tree _)) f)
  (define (repeated name)
    (define ids (hash-ref header name))
    (for/list ([_ (in-range n)])
      (car ids)))
  (define tree-bytes (tree->bytes header tree))
  (define head
    (header->bytes
     (hash-set* header 'n-trees n 'target-id (repeated 'target-id) 'class-id (repeated 'class-id))))
  (define start (bytes-length head))
  (define step (bytes-length tree-bytes))
  (define out (make-bytes (+ start (* n step))))
  (bytes-copy! out 0 head)
  (for ([t (in-range n)])
    (bytes-copy! out (+ start (* t step)) tree-bytes))
  out)

(define (with-header f . changes)
  (struct-copy host-forest f [header (apply hash-set* (host-forest-header f) changes)]))

(define (with-tree-field f t name update)
  (struct-copy host-forest
               f
               [trees
                (for/list ([tree (in-list (host-forest-trees f))]
                           [i (in-naturals)])
                  (if (= i t)
                      (hash-update tree name update)
                      tree))]))

(struct node (type left right feature default-left leaf threshold op category-right categories))

(define (subtree->nodes tree start)
  (define (with-children make left right)
    (define lefts (subtree->nodes left (add1 start)))
    (define middle (+ start 1 (length lefts)))
    (cons (make (add1 start) middle) (append lefts (subtree->nodes right middle))))
  (match tree
    [(split feature op threshold missing left right)
     (with-children (lambda (l r)
                      (node 1 l r feature (side->code missing 'left) 0 threshold op 0 '()))
                    left
                    right)]
    [(category-split feature categories in missing left right)
     (with-children
      (lambda (l r)
        (node 2 l r feature (side->code missing 'left) 0 0 #f (side->code in 'right) categories))
      left
      right)]
    [leaf (list (node 0 -1 -1 -1 0 leaf 0 #f 0 '()))]))

(define (side->code side marked)
  (if (eq? side marked) 1 0))

(define (list-ranges lists)
  (define-values (begins ends _end)
    (for/fold ([begins '()]
               [ends '()]
               [at 0])
              ([xs (in-list lists)])
      (define end (+ at (length xs)))
      (values (cons at begins) (cons end ends) end)))
  (values (reverse begins) (reverse ends)))

(define (tree->fields tree statistics?)
  (define nodes (subtree->nodes tree 0))
  (define n (length nodes))
  (define leaves (map node-leaf nodes))
  (define vectors
    (for/list ([leaf (in-list leaves)])
      (if (list? leaf)
          leaf
          '())))
  (define-values (vector-begins vector-ends) (list-ranges vectors))
  (define-values (category-begins category-ends) (list-ranges (map node-categories nodes)))
  (define (statistic of)
    (if statistics?
        (build-list n of)
        '()))
  (define present (statistic (lambda (i) (modulo i 2))))
  (hasheq 'n-nodes n
          'categorical (if (memv 2 (map node-type nodes)) 1 0)
          'type (map node-type nodes)
          'left (map node-left nodes)
          'right (map node-right nodes)
          'feature (map node-feature nodes)
          'default-left (map node-default-left nodes)
          'leaf-value (for/list ([leaf (in-list leaves)])
                        (if (list? leaf) 0 leaf))
          'threshold (map node-threshold nodes)
          'op (for/list ([n (in-list nodes)])
                (hash-ref op-codes (node-op n) 0))
          'category-right (map node-category-right nodes)
          'leaf-vector (append-map values vectors)
          'leaf-vector-begin vector-begins
          'leaf-vector-end vector-ends
          'categories (append-map node-categories nodes)
          'category-begin category-begins
          'category-end category-ends
          'data-count (statistic (lambda (i) (- (* 3 n) i)))
          'data-count-present present
          'sum-hess (statistic (lambda (i) (/ i 4)))
          'sum-hess-present present
          'gain (statistic (lambda (i) (/ i 8)))
          'gain-present present
          'n-optional-per-tree 0
          'n-optional-per-node 0))

(define (output-ids n-trees n-outputs vector-leaves?)
  (for/list ([i (in-range n-trees)])
    (if vector-leaves?
        -1
        (modulo i n-outputs))))

(define (make-host-forest trees
                          #:dtype [dtype 'float32]
                          #:task [task 'regressor]
                          #:n-features [n-features 1]
                          #:n-outputs [n-outputs 1]
                          #:vector-leaves? [vector-leaves? #f]
                          #:averages? [averages? #f]
                          #:postprocessor [postprocessor "identity"]
                          #:sigmoid-alpha [sigmoid-alpha 1]
                          #:base-scores [base-scores (build-list n-outputs (lambda (_) 0))]
                          #:statistics? [statistics? #f])
  (define classifies? (memq task '(binary-classifier classifier)))
  (define n-trees (length trees))
  (define ids (output-ids n-trees n-outputs vector-leaves?))
  (define zeros (build-list n-trees (lambda (_) 0)))
  (define type (hash-ref type-codes dtype))
  (host-forest (hasheq 'major 4
                       'minor 8
                       'patch 1
                       'threshold-type type
                       'leaf-type type
                       'n-trees n-trees
                       'n-features n-features
                       'task (hash-ref tasks task)
                       'averages (if averages? 1 0)
                       'n-targets (if classifies? 1 n-outputs)
                       'num-class (if classifies?
                                      (list n-outputs)
                                      (build-list n-outputs (lambda (_) 1)))
                       'leaf-shape (cond
                                     [(not vector-leaves?) '(1 1)]
                                     [classifies? (list 1 n-outputs)]
                                     [else (list n-outputs 1)])
                       'target-id (if classifies? zeros ids)
                       'class-id (if classifies? ids zeros)
                       'postprocessor postprocessor
                       'sigmoid-alpha sigmoid-alpha
                       'ratio-c 1
                       'base-scores base-scores
                       'attributes "{}"
                       'n-optional 0)
               (for/list ([tree (in-list trees)])
                 (tree->fields tree statistics?))))
