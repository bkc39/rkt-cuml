#lang racket/base

(require (only-in cuml with-native-models)
         (only-in cuml/ensemble
                  bytes->forest-model
                  forest-model-leaf-ids
                  forest-model-predict
                  forest-model-predict-per-tree)
         (only-in racket/match match-define)
         (only-in rackunit check-equal? check-true test-case)
         (only-in raft dtype shape)
         (only-in raft/tests/private/gpu test-gpu)
         (only-in "private/common-data.rkt" gamma unit-roundoff)
         (only-in "private/forest-answers.rkt"
                  answers
                  answers-leaf-ids
                  answers-per-tree
                  answers-values
                  forest-dtype
                  forest-features
                  model-matrix
                  predicted)
         (only-in "private/forest-data.rkt"
                  binary-forest
                  chain-tree
                  random-host-forest
                  random-rows
                  small-forest)
         (only-in "private/forest-predict-referee.rkt"
                  referee-average-factor
                  referee-leaf-ids
                  referee-output-leaves
                  referee-per-tree
                  referee-sums
                  referee-transform)
         (only-in "private/forest-referee.rkt"
                  bytes->host-forest
                  host-forest
                  host-forest->bytes
                  make-host-forest
                  split
                  with-header))

(define rows 40)

;; The forest as its bytes hold it, with every leaf rounded to its dtype.
(define (stored f)
  (bytes->host-forest (host-forest->bytes f)))

(define (rows-for f seed)
  (random-rows rows (forest-features f) seed))

;; For each row, how far rounding may move the largest of its sums.
(define (rounding f X)
  (match-define (host-forest (hash-table ['n-trees n-trees] ['base-scores base-scores]) _) f)
  (define factor (referee-average-factor f))
  (define relative (gamma (+ n-trees 3) (unit-of f)))
  (for/list ([row (in-list (referee-output-leaves f X))])
    (define magnitudes
      (for/list ([leaves (in-list row)]
                 [base (in-list base-scores)])
        (+ (/ (apply + (map abs leaves)) factor) (abs (inexact->exact base)))))
    (* relative (apply max magnitudes))))

(define (unit-of f)
  (inexact->exact (unit-roundoff (forest-dtype f))))

(define (exact-sums? f)
  (define factor (referee-average-factor f))
  (= factor (expt 2 (sub1 (integer-length (truncate factor))))))

(define (identity? f)
  (match-define (host-forest header _) f)
  (equal? (hash-ref header 'postprocessor) "identity"))

(define (check-values f X got #:slacks [slacks (rounding f X)])
  (define ulps
    (if (identity? f)
        0
        (* 16 (unit-of f))))
  (define wanted (referee-sums f X))
  (check-equal? (map length got) (map length wanted))
  (for ([row (in-list got)]
        [sums (in-list wanted)]
        [slack (in-list slacks)]
        [i (in-naturals)])
    (define least (referee-transform f sums (- slack)))
    (define most (referee-transform f sums slack))
    (check-true (for/and ([v (in-list row)]
                          [low (in-list least)]
                          [high (in-list most)])
                  (<= (* (- 1 ulps) (inexact->exact low))
                      (inexact->exact v)
                      (* (+ 1 ulps) (inexact->exact high))))
                (format "row ~a: got ~e, expected ~e to ~e" i row least most))))

(define (no-slack X)
  (for/list ([_ (in-list X)])
    0))

(define (check-forests check #:of [forest-of random-host-forest])
  (for ([seed (in-range 32)])
    (test-case (format "seed ~a" seed)
      (define f (stored (forest-of seed)))
      (define X (rows-for f seed))
      (check f X (predicted f X)))))

(define (check-rows= got want)
  (check-equal? (map length got) (map length want))
  (check-true (for/and ([g (in-list got)]
                        [w (in-list want)])
                (andmap = g w))
              (format "got ~e, expected ~e" got want)))

(test-gpu "each row reaches the leaf the referee walks to, whatever is missing or infinite"
  (check-forests (lambda (f X got) (check-equal? (answers-leaf-ids got) (referee-leaf-ids f X)))))

(test-gpu "a tree's own columns are the values of the leaf it reaches"
  (check-forests (lambda (f X got) (check-rows= (answers-per-tree got) (referee-per-tree f X)))))

(test-gpu "sums that the dtype can hold are averaged, shifted and transformed as the referee does"
  (check-forests (lambda (f X got)
                   (when (exact-sums? f)
                     (check-values f X (answers-values got) #:slacks (no-slack X))))))

(define (with-thirds seed)
  (define f (random-host-forest seed))
  (match-define (host-forest header trees) f)
  (define (thirds leaves)
    (for/list ([v (in-list leaves)])
      (/ v 3)))
  (host-forest (hash-update header 'base-scores (lambda (scores) (map add1 scores)))
               (for/list ([tree (in-list trees)])
                 (hash-update (hash-update tree 'leaf-value thirds) 'leaf-vector thirds))))

(test-gpu "sums that are rounded stay within the bound of their rounding"
  (check-forests #:of with-thirds (lambda (f X got) (check-values f X (answers-values got)))))

(test-gpu "a sigmoid is as steep as the forest says"
  (define f
    (stored (with-header (small-forest 'float64) 'postprocessor "sigmoid" 'sigmoid-alpha 2.5)))
  (define X (rows-for f 7))
  (check-values f X (answers-values (predicted f X))))

(test-gpu "a binary forest has one column, a probability under a sigmoid and a margin without"
  (for* ([postprocessor (in-list '("sigmoid" "identity"))]
         [dtype (in-list '(float32 float64))])
    (define f (stored (binary-forest postprocessor dtype)))
    (define X (rows-for f 11))
    (define got (answers-values (predicted f X)))
    (check-equal? (map length got) (map (lambda (_) 1) X))
    (check-values f X got #:slacks (no-slack X))))

(test-gpu "answers have a row for each row of X, and leaf ids are int32"
  (for ([seed (in-range 4)])
    (define f (random-host-forest seed))
    (match-define (host-forest (hash-table ['n-trees n-trees] ['leaf-shape (list a b)]) _) f)
    (define n-outputs (+ 2 (modulo seed 3)))
    (define X (model-matrix f rows seed))
    (with-native-models
     ([m (bytes->forest-model (host-forest->bytes f))])
     (define (check-shape answer columns dt)
       (check-equal? (list (shape answer) (dtype answer)) (list (list rows columns) dt)))
     (check-shape (forest-model-predict m X) n-outputs (forest-dtype f))
     (check-shape (forest-model-predict-per-tree m X) (* n-trees a b) (forest-dtype f))
     (check-shape (forest-model-leaf-ids m X) n-trees 'int32))))

(test-gpu "a tree of one node has leaf 0, for a missing value too"
  (define f (make-host-forest (list 1/2 (split 0 '< 1 'right 1 2) 3)))
  (match-define (answers values _ ids) (predicted f '((0.0) (2.0) (+nan.0))))
  (check-equal? ids '((0 1 0) (0 2 0) (0 2 0)))
  (check-equal? values '((4.5) (5.5) (5.5))))

(test-gpu "a row's answers do not depend on the rows beside it"
  (for ([seed (in-list '(0 3 5 6))])
    (test-case (format "seed ~a" seed)
      (define f (random-host-forest seed))
      (define X (rows-for f seed))
      (match-define (answers values per-tree ids) (predicted f X))
      (check-equal? (map length (list values per-tree ids)) (list rows rows rows))
      (for ([row (in-list X)]
            [v (in-list values)]
            [p (in-list per-tree)]
            [id (in-list ids)])
        (check-equal? (predicted f (list row)) (answers (list v) (list p) (list id)))))))

(test-gpu "rows of 20,000 and 30,000 columns are read to their last column"
  (for* ([columns (in-list '(20000 30000))]
         [dtype (in-list '(float32 float64))])
    (define last-column (sub1 columns))
    (define f
      (make-host-forest (for/list ([t (in-range 16)])
                          (split last-column '<= t 'left t (split 0 '< t 'right (- t) 1/2)))
                        #:dtype dtype
                        #:n-features columns))
    (define X
      (for/list ([i (in-range 8)])
        (for/list ([j (in-range columns)])
          (exact->inexact (modulo (+ (* 5 i) j) 16)))))
    (match-define (answers values per-tree ids) (predicted f X))
    (check-equal? ids (referee-leaf-ids f X))
    (check-rows= per-tree (referee-per-tree f X))
    (check-rows= values (referee-sums f X))))

(test-gpu "a forest of 1000 classes predicts every class of every row"
  (define classes 1000)
  (define (leaf i)
    (for/list ([c (in-range classes)])
      (/ (modulo (* (add1 i) c) 64) 64)))
  (define f
    (make-host-forest (for/list ([_ (in-range 32)])
                        (chain-tree 5 leaf))
                      #:task 'classifier
                      #:n-outputs classes
                      #:vector-leaves? #t
                      #:averages? #t))
  (define X
    (for/list ([i (in-range 40)])
      (list (exact->inexact (modulo i 7)))))
  (match-define (answers values per-tree _) (predicted f X))
  (check-rows= values (referee-sums f X))
  (check-rows= per-tree (referee-per-tree f X)))
