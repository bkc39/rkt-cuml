#lang racket/base

(require (only-in "forest-referee.rkt" category-split make-host-forest split))

(provide binary-forest
         chain-tree
         documented-forest
         many-class-forest
         random-host-forest
         random-rows
         small-forest)

(define (dyadic most)
  (/ (- (random (* 2 16 most)) (* 16 most)) 16))

(define (pick-one xs)
  (list-ref xs (random (length xs))))

(define (random-side)
  (pick-one '(left right)))

(define (random-categories)
  (for/list ([c (in-range 40)]
             #:when (or (= c 33) (zero? (random 5))))
    c))

(define (random-tree depth n-features leaf #:categorical? [categorical? #f])
  (define (grow levels)
    (cond
      [(or (zero? levels) (zero? (random 6))) (leaf)]
      [(and categorical? (zero? (random 3)))
       (category-split (random n-features)
                       (random-categories)
                       (random-side)
                       (random-side)
                       (grow (sub1 levels))
                       (grow (sub1 levels)))]
      [else
       (split (random n-features)
              (pick-one '(< <= > >=))
              (dyadic 4)
              (random-side)
              (grow (sub1 levels))
              (grow (sub1 levels)))]))
  (grow depth))

(define (chain-tree depth [leaf values])
  (for/fold ([tree (leaf depth)]) ([i (in-range (sub1 depth) -1 -1)])
    (split 0 '<= i 'left (leaf i) tree)))

;; Each seed fixes one shape of forest; eight seeds in a row cover both dtypes,
;; both kinds of leaf and averaging on and off.
(define (random-host-forest seed)
  (define dtype (if (bitwise-bit-set? seed 0) 'float64 'float32))
  (define vector-leaves? (bitwise-bit-set? seed 1))
  (define averages? (bitwise-bit-set? seed 2))
  (define n-outputs (+ 2 (modulo seed 3)))
  (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
    (random-seed (+ 1970 seed))
    (define n-features (add1 (random 6)))
    (define (leaf . _)
      (if vector-leaves?
          (for/list ([_ (in-range n-outputs)])
            (dyadic 2))
          (dyadic 2)))
    (define trees
      (list* (leaf)
             (chain-tree 60 leaf)
             (for/list ([_ (in-range (- (* 4 n-outputs) 2))])
               (random-tree 5 n-features leaf #:categorical? (even? (quotient seed 8))))))
    (make-host-forest trees
                      #:dtype dtype
                      #:task (if (= (modulo seed 5) 4) 'regressor 'classifier)
                      #:n-features n-features
                      #:n-outputs n-outputs
                      #:vector-leaves? vector-leaves?
                      #:averages? averages?
                      #:postprocessor (pick-one '("identity" "softmax" "sigmoid"))
                      #:statistics? (even? (quotient seed 2)))))

;; Values on and between the thresholds, categories in and past the lists, and
;; all that is not a number.
(define (random-rows n n-features seed #:special [special '(+nan.0 +inf.0 -inf.0)])
  (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
    (random-seed seed)
    (for/list ([_ (in-range n)])
      (for/list ([_ (in-range n-features)])
        (case (random 8)
          [(0) (pick-one special)]
          [(1 2) (exact->inexact (random 45))]
          [(3) (pick-one '(-0.0 -0.5 -1.0 1e10 -1e10))]
          [else (exact->inexact (dyadic 4))])))))

(define small-trees
  (list
   (split 0 '<= 1/2 'left 1/4 (split 1 '> 2 'right 1/2 (category-split 0 '(1 3) 'left 'right -1 3)))
   (split 1 '< 1 'right 2 -2)
   3/4))

(define (small-forest [dtype 'float32])
  (make-host-forest small-trees #:dtype dtype #:n-features 2 #:averages? #t))

;; What XGBoost and LightGBM write for two classes: one output, their margin.
(define (binary-forest postprocessor [dtype 'float32])
  (make-host-forest small-trees
                    #:dtype dtype
                    #:task 'binary-classifier
                    #:n-features 2
                    #:base-scores '(-1/4)
                    #:postprocessor postprocessor))

;; One tree whose device memory is nearly all leaf vectors.
(define (many-class-forest #:leaves leaves #:classes classes)
  (define values (build-list classes (lambda (c) (/ (modulo c 7) 8))))
  (make-host-forest (list (chain-tree (sub1 leaves) (lambda (_) values)))
                    #:task 'classifier
                    #:n-outputs classes
                    #:vector-leaves? #t))

;; cuml-doc's reference/data/forest.tl holds these bytes.
(define (documented-forest)
  (make-host-forest (list (split 0 '<= 1/2 'left '(3/4 1/4) '(1/4 3/4))
                          (split 1 '< 2 'right '(1 0) (split 0 '> 1/4 'left '(0 1) '(1/2 1/2)))
                          '(1/2 1/2))
                    #:task 'classifier
                    #:n-features 2
                    #:n-outputs 2
                    #:vector-leaves? #t
                    #:averages? #t))
