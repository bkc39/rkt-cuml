;; Gates for the racket-dev plugin's runner (hooks/gate.rkt) and pre-push hook.
;;
;;   racket <plugin>/hooks/gate.rkt . all      ; everything, in this order
;;   racket <plugin>/hooks/gate.rkt . push     ; the subset the pre-push hook runs
;;   racket <plugin>/hooks/gate.rkt . docs     ; one gate by name
;;
;; A command whose first word is `nix` runs as is; every other command is
;; prefixed by `shell`. nix reads the git-tracked tree, so stage new files
;; before any nix gate.

((shell "nix develop --max-jobs 1 --cores 4 --command")
 (base-ref "master")
 (gates
  (native         "nix run --max-jobs 1 --cores 4 .#copy-native-libs")
  (format         "nix fmt --max-jobs 1 --cores 4 -- --ci")
  (no-syntax-rule ("scripts/no-syntax-rule.sh" #:shell ""))
  (no-raw-malloc  ("scripts/no-raw-malloc.sh" #:shell ""))
  (no-noqa        ("scripts/no-noqa.sh" #:shell ""))
  (no-twin-copies ("scripts/no-twin-copies.sh" #:shell ""))
  (no-positional-access ("scripts/no-positional-access.sh" #:shell ""))
  (gpu-suite-signals ("scripts/gpu-suite-signals.sh" #:shell ""))
  (gate-constants ("scripts/gate-constants.sh" #:shell ""))
  (layout         "racket scripts/check-layout.rkt")
  (pkg-deps       "scripts/pkg-deps.sh cuml-core-lib cuml-cluster-lib cuml-decomposition-lib cuml-ensemble-lib cuml-linear-model-lib cuml-manifold-lib cuml-metrics-lib cuml-neighbors-lib cuml-preprocessing-lib cuml-svm-lib cuml-lib cuml-doc cuml-test cuml-glmnet-test cuml")
  (review         "scripts/review.sh")
  (compile        "raco make -v cuml-lib/cuml/main.rkt cuml-doc/cuml/scribblings/cuml.scrbl scripts/check-layout.rkt scripts/check-bindings.rkt scripts/check-doc-links.rkt")
  (test           "scripts/timed-tests.sh cuml-test cuml-glmnet-test lint scripts/check-layout.rkt scripts/check-bindings.rkt scripts/check-doc-links.rkt scripts/no-twin-copies-test.rkt scripts/no-noqa-test.rkt scripts/timed-tests-test.rkt")
  (bindings       "racket scripts/check-bindings.rkt")
  (sanitizers     "nix build --max-jobs 1 --cores 4 --no-link .#checks.x86_64-linux.shim-sanitizers")
  (gpu            "scripts/gpu-suite.sh")
  (resyntax       "scripts/resyntax.sh")
  (docs           "scripts/render-docs.sh .scratch/docs")
  (check          "nix flake check --max-jobs 1 --cores 4"))
 (push-gates (format no-syntax-rule no-raw-malloc no-noqa no-twin-copies no-positional-access gpu-suite-signals gate-constants layout pkg-deps review compile test bindings)))
