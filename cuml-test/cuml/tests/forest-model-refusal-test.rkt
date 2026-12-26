#lang racket/base

(require (only-in cuml native-model-release!)
         (only-in cuml/ensemble bytes->forest-model forest-model->bytes)
         (only-in rackunit check-equal? test-case)
         (only-in raft list*->device-matrix)
         (only-in raft/tests/private/collect drain-finalizers!)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in raft/tests/private/probe probe-pool-used)
         (only-in "private/common-data.rkt" with-element)
         (only-in "private/cuml-error.rkt" check-cuml-error)
         (only-in "private/device-memory.rkt" process-device-bytes)
         (only-in "private/forest-data.rkt" random-host-forest small-forest)
         (only-in "private/forest-referee.rkt"
                  category-split
                  host-forest->bytes
                  make-host-forest
                  split
                  with-header
                  with-tree-field)
         (only-in "private/process-memory.rkt" test-process-memory))

(define forest (small-forest))
(define whole (host-forest->bytes forest))

(define ((element i v) xs)
  (with-element xs i v))

(define ((but-last by) xs)
  (reverse (list-tail (reverse xs) by)))

(define (check-refused message bytes)
  (test-case message
    (check-cuml-error 'logic
                      (string-append "bytes->forest-model: bytes: " message)
                      (lambda () (bytes->forest-model bytes)))))

(define (check-header message #:of [f forest] . changes)
  (check-refused message (host-forest->bytes (apply with-header f changes))))

(define (check-tree message t name update #:of [f forest])
  (check-refused message (host-forest->bytes (with-tree-field f t name update))))

(define (check-threshold message op threshold)
  (check-refused message
                 (host-forest->bytes (make-host-forest (list (split 0 op threshold 'left 1 2))))))

(define two-outputs (make-host-forest (list 1 2 3 4) #:n-outputs 2 #:averages? #t #:task 'classifier))

(define two-value-split
  (make-host-forest (list (split 0 '< 1 'left '(1 2) '(3 4)))
                    #:n-outputs 2
                    #:vector-leaves? #t
                    #:task 'classifier))

(define (category-stumps categories)
  (host-forest->bytes (make-host-forest (for/list ([listed (in-list categories)])
                                          (category-split 0 listed 'left 'right 1 2)))))

(define two-values
  (make-host-forest (list '(1 2) '(3 4)) #:n-outputs 2 #:vector-leaves? #t #:task 'classifier))

(test-gpu "bytes that are not a whole forest are refused by what is wrong with them"
  (check-cuml-error 'logic
                    "bytes->forest-model: bytes: expected a byte string, got \"forest.tl\""
                    (lambda () (bytes->forest-model "forest.tl")))
  (check-refused "not a Treelite model" #"")
  (check-refused "not a Treelite model" (make-bytes 4096 65))
  (check-refused "ends at byte 100, inside its header; pass the whole model" (subbytes whole 0 100))
  (check-refused "ends at byte 600, inside tree 0; pass the whole model" (subbytes whole 0 600))
  (check-refused (format "ends at byte ~a, inside tree 2; pass the whole model"
                         (sub1 (bytes-length whole)))
                 (subbytes whole 0 (sub1 (bytes-length whole))))
  (check-refused "3 bytes follow the last tree" (bytes-append whole #"abc")))

(test-gpu "bytes of a Treelite this library cannot read are refused with that version"
  (define (check-version major minor)
    (check-header (format "written by Treelite ~a.~a.1, expected 4.0 to 4.8" major minor)
                  'major
                  major
                  'minor
                  minor))
  (check-version 3 9)
  (check-version 4 9)
  (check-version 5 0))

(test-gpu "a header that does not fit its forest is refused"
  (check-header "expected thresholds and leaves both float32 or both float64" 'leaf-type 1)
  (check-header "expected at least 1 tree, got 0" 'n-trees 0)
  (check-header "expected 1 to 536870912 features, got 0" 'n-features 0)
  (check-header "unknown task type 5" 'task 5)
  (check-header "its postprocessor is not one this library can apply" 'postprocessor "max_index")
  (check-header "average_tree_output 0 is neither true nor false" 'averages 2)
  (check-header "1 targets have 2 class counts" 'num-class '(1 1))
  (check-header "target 0 has 0 classes, expected at least 1" 'num-class '(0))
  (check-header "a classifier of 2 targets; expected a single target"
                'task
                2
                'n-targets
                2
                'num-class
                '(1 1))
  (check-header "a binary classifier of 2 classes; expected 1, or the multi-class task"
                'task
                0
                'num-class
                '(2))
  (check-header "expected a leaf shape of 2 sizes" 'leaf-shape '(1))
  (check-header "leaves of shape 1x2 do not fit a forest of 1 output" 'leaf-shape '(1 2))
  (check-header "0 base scores for 1 output" 'base-scores '())
  (check-header "2 target ids and 3 class ids for 3 trees" 'target-id '(0 0))
  (check-header "tree 1 belongs to output 1, expected 0" 'target-id '(0 1 0))
  (check-header "tree 2 belongs to class 1, expected 0" 'class-id '(0 0 1))
  (check-header #:of two-outputs "tree 1 belongs to output 0, expected 1" 'class-id '(0 0 0 1))
  (check-header #:of two-values "tree 0 belongs to output 0, expected -1" 'class-id '(0 1))
  (check-refused "3 trees cannot average evenly over 2 outputs"
                 (host-forest->bytes
                  (make-host-forest (list 1 2 3) #:n-outputs 2 #:averages? #t #:task 'classifier)))
  (check-header "carries optional fields this library does not know" 'n-optional 1))

(test-gpu "arrays that do not match a tree's nodes are refused"
  (check-tree "tree 1: expected at least 1 node, got 0" 1 'n-nodes (lambda (_) 0))
  (check-tree "tree 1: 2 values of threshold for 3 nodes" 1 'threshold (but-last 1))
  (check-tree "tree 1: 1 value of data count for 3 nodes" 1 'data-count (lambda (_) '(7)))
  (check-tree "tree 0: default direction 3 is neither true nor false" 0 'default-left (element 3 2))
  (check-tree "tree 0: carries optional fields this library does not know"
              0
              'n-optional-per-node
              (lambda (_) 1)))

(test-gpu "nodes that do not form one tree are refused"
  (check-tree "tree 1, node 0: left child 9 is not a node of this tree" 1 'left (element 0 9))
  (check-tree "tree 1, node 0: right child -1 is not a node of this tree" 1 'right (element 0 -1))
  (check-tree "tree 0, node 2: left child 0 already has a parent" 0 'left (element 2 0))
  (check-tree "tree 0, node 2: left child 4 already has a parent" 0 'left (element 2 4))
  (check-tree "tree 1, node 1: a leaf has children" 1 'left (element 1 2))
  (check-tree "tree 1, node 1: unknown node type 3" 1 'type (element 1 3))
  (check-refused "tree 1, node 3: no path from the root reaches it"
                 (host-forest->bytes
                  (for/fold ([f (with-tree-field forest 1 'n-nodes add1)])
                            ([name (in-list '(type left
                                                   right
                                                   feature
                                                   default-left
                                                   leaf-value
                                                   threshold
                                                   op
                                                   category-right
                                                   leaf-vector-begin
                                                   leaf-vector-end
                                                   category-begin
                                                   category-end))]
                             [v (in-list '(0 -1 -1 -1 0 1 0 0 0 0 0 0 0))])
                    (with-tree-field f 1 name (lambda (xs) (append xs (list v))))))))

(test-gpu "splits that nvForest would misread are refused"
  (check-tree "tree 0, node 2: feature 2 is not one of 2" 0 'feature (element 2 2))
  (check-tree "tree 0, node 2: expected the operator <, <=, > or >=" 0 'op (element 2 1))
  (check-threshold "tree 0, node 0: its threshold is NaN" '< +nan.0)
  (define at-infinity
    "tree 0, node 0: its threshold is +inf with <= or >; use the largest finite threshold")
  (check-threshold at-infinity '<= +inf.0)
  (check-threshold at-infinity '> +inf.0)
  (check-tree "tree 0, node 4: its category list is empty, and no other split lists a category"
              0
              'category-begin
              (element 4 2))
  (check-refused "tree 4, node 0: the forest's categories need more than 1 GiB; number them from 0"
                 (category-stumps (for/list ([_ (in-range 5)])
                                    '(2147483646))))
  (check-tree "tree 0, node 4: its category list is 0 to 3 of 2" 0 'category-end (element 4 3))
  (check-tree "tree 0, node 4: its category list overlaps another node's"
              0
              'category-end
              (element 0 1))
  (check-tree "tree 0, node 4: category 4294967295 is more than 2147483646"
              0
              'categories
              (lambda (_) '(1 4294967295))))

(test-gpu "leaves that do not match the forest's outputs are refused"
  (check-tree #:of two-values
              "tree 1, node 0: its leaf has 1 value, expected 2"
              1
              'leaf-vector-end
              (lambda (_) '(1)))
  (check-tree #:of two-values
              "tree 1, node 0: its leaf vector is 0 to 3 of 2"
              1
              'leaf-vector-end
              (lambda (_) '(3)))
  (check-refused "tree 1, node 0: a forest cannot mix scalar and vector leaves"
                 (host-forest->bytes (make-host-forest (list '(1) 2))))
  (check-tree #:of (with-tree-field two-value-split 0 'leaf-vector (lambda (xs) (append xs '(5))))
              "tree 0, node 0: a split has a leaf vector"
              0
              'leaf-vector-end
              (element 0 1)))

(test-gpu "a split without categories is accepted beside one that lists some"
  (for ([categories (in-list '((() (0)) ((40) ())))])
    (native-model-release! (bytes->forest-model (category-stumps categories)))))

(test-gpu "the largest finite threshold is accepted where +inf is not"
  (define most 3.4028234663852886e38)
  (native-model-release!
   (bytes->forest-model
    (host-forest->bytes (make-host-forest (list (split 0 '<= most 'left 1 2)
                                                (split 0 '< +inf.0 'left 1 2)
                                                (split 0 '> -inf.0 'left 1 2)))))))

(test-gpu "forest-model->bytes refuses what is not a live forest-model"
  (define X (list*->device-matrix '((1 2)) #:dtype 'float32))
  (check-cuml-error 'logic
                    (format "forest-model->bytes: model: expected a forest-model, got ~e" X)
                    (lambda () (forest-model->bytes X)))
  (define m (bytes->forest-model whole))
  (native-model-release! m)
  (check-cuml-error 'logic
                    "forest-model->bytes: model: expected a live model, got a released one"
                    (lambda () (forest-model->bytes m))))

(test-process-memory "a refused load leaves this process's device memory as it was"
  (native-model-release! (bytes->forest-model whole))
  (drain-finalizers!)
  (define held (process-device-bytes))
  (define used (probe-pool-used 0))
  (define large (host-forest->bytes (random-host-forest 3)))
  (for ([cut (in-range 0 (bytes-length large) 997)])
    (check-cuml-error 'logic
                      #rx"^bytes->forest-model: bytes: "
                      (lambda () (bytes->forest-model (subbytes large 0 cut)))))
  (drain-finalizers!)
  (check-equal? (probe-pool-used 0) used)
  (check-equal? (process-device-bytes) held))
