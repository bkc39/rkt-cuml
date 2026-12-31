{
  description = "rkt-cuml - Racket bindings to NVIDIA cuML";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/07e1d92cdc0ed416cfa11ff3ca40d17e61cfba7a";
    treefmt-nix.url = "github:numtide/treefmt-nix";
    treefmt-nix.inputs.nixpkgs.follows = "nixpkgs";
    # The shim links rkt-raft's RAPIDS set, which must be exactly the one
    # libraftrkt was built against: RAFT has no versioned namespace.
    rkt-raft.url = "github:bkc39/rkt-raft/d9b2ef1e1792a255a224aaf0b95f3fa55cb7d2a6";
    rkt-raft.inputs.nixpkgs.follows = "nixpkgs";
    rkt-raft.inputs.treefmt-nix.follows = "treefmt-nix";
    # Ahead of rkt-raft's pin: the guide's digits are in datasets-uci.
    rkt-raft.inputs.datasets-src = {
      url = "github:bkc39/datasets/7c95ced319b8d76a0f437e070c3e8ffad6d30e56";
      flake = false;
    };
    # A test-only oracle: cuml-glmnet-test's parity tests against glmnet's
    # coordinate descent. Its Racket dependencies are rkt-raft's pins.
    glmnet.url = "github:bkc39/glmnet/779a706b021e1cea74e7c127e555eb92a3fdeb52";
    glmnet.inputs.nixpkgs.follows = "nixpkgs";
    glmnet.inputs.rkt-polars.follows = "rkt-raft/rkt-polars";
    glmnet.inputs.datasets-src.follows = "rkt-raft/datasets-src";
    glmnet.inputs.data-frame-src.follows = "rkt-raft/data-frame-src";
    glmnet.inputs.al2-test-runner-src.follows = "rkt-raft/al2-test-runner-src";
  };

  outputs =
    {
      self,
      nixpkgs,
      treefmt-nix,
      rkt-raft,
      glmnet,
    }:
    let
      system = "x86_64-linux";
      version = "0.1.0";
      minRacketVersion = "9.3";
      cudaArchitectures = "86";
      buildJobs = 4;
      capJobs = ''
        NIX_BUILD_CORES=$(( NIX_BUILD_CORES < ${toString buildJobs} ? NIX_BUILD_CORES : ${toString buildJobs} ))
        export CMAKE_BUILD_PARALLEL_LEVEL=$NIX_BUILD_CORES
      '';

      families = [
        "cluster"
        "decomposition"
        "ensemble"
        "linear-model"
        "manifold"
        "metrics"
        "neighbors"
        "preprocessing"
        "svm"
      ];
      cumlPackages = map (f: "cuml-${f}-lib") families ++ [
        "cuml-core-lib"
        "cuml-lib"
        "cuml-doc"
        "cuml-test"
        "cuml-glmnet-test"
        "cuml"
      ];
      cumlPackageNames = lib.concatStringsSep " " cumlPackages;

      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
      inherit (pkgs) lib;
      # Only one libnvJitLink.so.13 loads per process, and libcuvs needs 13.4's
      # versioned symbols, so every library gets the one rkt-raft's set carries,
      # its output unspecified so that dependents pick theirs.
      cudaPackages = pkgs.cudaPackages_13.overrideScope (
        _: _: {
          libnvjitlink = (lib.findFirst (p: p.pname == "libnvjitlink") null rapids.cudaLibs).out // {
            outputSpecified = false;
          };
        }
      );
      racket = pkgs.racket;

      raft = rkt-raft.packages.${system};
      glmnetNative = glmnet.packages.${system}.native;
      raftInputs = rkt-raft.inputs;
      inherit (raft) rapids;
      pythonEnv = raft.python-twins;
      racketTools = pkgs.callPackage ./nix/racket-tools.nix { inherit racket; };
      treefmtEval = treefmt-nix.lib.evalModule pkgs (
        import "${rkt-raft}/nix/treefmt.nix" { inherit racketTools; }
      );

      cudaDevLibs = with cudaPackages; [
        cuda_cudart
        libcublas
        libcurand
        libcusolver
        libcusparse
      ];

      # The header-only qn solver behind libcuml's qnFit, for the shim's
      # weighted softmax (#124): the release of the RAPIDS set's libcuml.
      cumlSrc = pkgs.fetchFromGitHub {
        owner = "rapidsai";
        repo = "cuml";
        rev = "26a99d4566bf278fb131a8799a87570397230613";
        hash = "sha256-cDOV/9HRINhqTbJD7SofnXx9Cu6EzPyeexAPWsMWZqw=";
      };

      ensembleDeps = pkgs.callPackage ./nix/ensemble-deps.nix {
        inherit (rapids) libnvforest;
      };

      shim = cudaPackages.backendStdenv.mkDerivation {
        pname = "cumlrkt";
        inherit version;
        src = ./shim;
        outputs = [
          "out"
          "tests"
        ];
        nativeBuildInputs = [
          pkgs.cmake
          pkgs.ninja
          cudaPackages.cuda_nvcc
        ];
        buildInputs = [
          rapids
          raft.shim
          raft.raft-dev
          ensembleDeps.treelite
          ensembleDeps.nvforest-headers
          pkgs.gtest
        ]
        ++ cudaDevLibs;
        # As rkt-raft's shim: with _FORTIFY_SOURCE and nixpkgs'
        # -fno-strict-overflow, GCC 15 reports a null snprintf destination in
        # raft/core/error.hpp.
        hardeningDisable = [ "strictoverflow" ];
        cmakeFlags = [
          "-DBUILD_TESTING=ON"
          "-DCMAKE_CUDA_ARCHITECTURES=${cudaArchitectures}"
          "-DCUMLRKT_TESTS_PREFIX=${placeholder "tests"}"
          "-DCUML_SOURCE_DIR=${cumlSrc}/cpp/src"
        ];
        preBuild = capJobs;
        doCheck = true;
        checkPhase = ''
          runHook preCheck
          ctest -j1 --output-on-failure
          runHook postCheck
        '';
      };

      sanitizerOptions = {
        asan = "protect_shadow_gap=0:detect_leaks=1:detect_stack_use_after_return=1:abort_on_error=1";
        ubsan = "print_stacktrace=1:halt_on_error=1";
      };

      shimSanitizers = shim.overrideAttrs (old: {
        pname = "cumlrkt-sanitizers";
        cmakeFlags = old.cmakeFlags ++ [ "-DCUMLRKT_SANITIZE=ON" ];
        hardeningDisable = [
          "fortify"
          "fortify3"
          "strictoverflow"
        ];
        checkPhase = ''
          runHook preCheck
          export ASAN_OPTIONS=${sanitizerOptions.asan}
          export UBSAN_OPTIONS=${sanitizerOptions.ubsan}
          ${lib.optionalString (builtins.pathExists ./shim/sanitizers/lsan.supp) "export LSAN_OPTIONS=suppressions=${./shim/sanitizers/lsan.supp}"}
          ctest -j1 --output-on-failure
          runHook postCheck
        '';
      });

      # An in-place write rewrites pages a live process has mapped (rktorch
      # #72); rename leaves the old inode to whoever still runs it.
      stageNativeLibs = src: ''
        _stage_failed=0
        ${lib.concatMapStrings (family: ''
          _dest="$PWD/cuml-${family}-lib/cuml/${family}/native-libs"
          mkdir -p "$_dest"
          for _f in ${src}/lib/libcumlrkt_${builtins.replaceStrings [ "-" ] [ "_" ] family}.*; do
            _b=$(basename "$_f")
            if cmp -s "$_f" "$_dest/$_b"; then
              continue
            fi
            if cp -f "$_f" "$_dest/.$_b.tmp.$$" \
               && chmod 0555 "$_dest/.$_b.tmp.$$" \
               && mv -f "$_dest/.$_b.tmp.$$" "$_dest/$_b"; then
              echo "Staged $_b from ${src}"
            else
              rm -f "$_dest/.$_b.tmp.$$"
              echo "ERROR: staging $_b failed; the existing shim stays in place" >&2
              _stage_failed=1
            fi
          done
        '') families}
      '';

      installThreading = skip: ''
        raco pkg install --batch -j 4 --copy --no-docs --deps fail --scope user ${skip} \
          ${racketTools.sources}/threading-lib
      '';

      # rkt-raft's recipe at rkt-raft's pins, datasets aside: raft's build-deps
      # (polars, datasets) installed offline, so raft installs with --deps fail;
      # datasets-core is also cuml-lib's runtime dependency.
      installDocsDeps = skip: ''
        raco pkg install --batch -j 4 --copy --no-docs --scope user ${skip} \
          ${raftInputs.rkt-polars.packages.${system}.racket-deps}/*/
        _polars_src="$(mktemp -d)/polars"
        cp -r ${raftInputs.rkt-polars}/polars "$_polars_src"
        chmod -R u+w "$_polars_src"
        cp ${raftInputs.rkt-polars}/polars/native-libs/candidates/linux/libcompat.so "$_polars_src/native-libs/"
        rm -rf "$_polars_src/native-libs/candidates"
        raco pkg install --batch -j 4 --copy --no-docs --scope user ${skip} --name polars "$_polars_src"
        raco pkg install --batch --deps fail --no-setup --copy --scope user ${skip} \
          --name al2-test-runner ${raftInputs.al2-test-runner-src}
        raco pkg install --batch --deps fail --no-setup --copy --scope user ${skip} \
          --name data-frame ${raftInputs.data-frame-src}
        raco pkg install --batch --deps fail --no-setup --copy --scope user ${skip} \
          --name datasets-core ${raftInputs.datasets-src}/datasets-core
        for _datasets_pkg in datasets-r datasets-uci datasets-islr datasets-fetch; do
          raco pkg install --batch --deps fail --no-setup --copy --scope user ${skip} \
            --name "$_datasets_pkg" "${raftInputs.datasets-src}/$_datasets_pkg"
        done
        raco pkg install --batch --deps fail --no-setup --copy --scope user ${skip} \
          --name datasets ${raftInputs.datasets-src}/datasets
      '';

      # glmnet, cuml-glmnet-test's oracle, from a writable copy: its pre-installer
      # stages libglmnetcompat from GLMNET_NATIVE_LIB_PATH into native-libs.
      installGlmnet = skip: ''
        export GLMNET_NATIVE_LIB_PATH=${glmnetNative}
        ${copyGlmnet skip}
      '';

      copyGlmnet = skip: ''
        _glmnet_src="$(mktemp -d)/glmnet"
        cp -r ${glmnet}/glmnet "$_glmnet_src"
        chmod -R u+w "$_glmnet_src"
        raco pkg install --batch --deps fail --no-setup --copy --scope user ${skip} \
          --name glmnet "$_glmnet_src"
      '';

      # raft is linked from a writable copy of the whole rkt-raft tree: its
      # manual excerpts files outside raft/ (rkt-raft #23), and its
      # pre-installer stages libraftrkt into raft/native-libs. Its
      # raft-x86_64-linux dependency is the in-tree package, which holds no
      # libraries: RAFT_NATIVE_LIB_PATH supplies the nix-built shim.
      installRaft = dest: skip: ''
        export RAFT_NATIVE_LIB_PATH=${raft.shim}
        ${linkRaft dest skip}
      '';

      linkRaft = dest: skip: ''
        _raft_root="${dest}"
        if [ ! -d "$_raft_root/raft" ]; then
          rm -rf "$_raft_root"
          mkdir -p "$(dirname "$_raft_root")"
          find "$(dirname "$_raft_root")" -maxdepth 1 -name "$(basename "$_raft_root").partial.*" \
            -mmin +60 -exec rm -rf -- {} +
          _raft_partial=$(mktemp -d "$_raft_root.partial.XXXXXX")
          cp -r ${rkt-raft}/. "$_raft_partial" || { rm -rf "$_raft_partial"; false; }
          chmod -R u+w "$_raft_partial"
          mv -T "$_raft_partial" "$_raft_root" || { rm -rf "$_raft_partial"; [ -d "$_raft_root/raft" ]; }
        fi
        raco pkg install --batch --deps fail --no-setup --link --scope user ${skip} \
          --name raft-x86_64-linux "$_raft_root/raft-x86_64-linux"
        raco pkg install --batch --deps fail --no-setup --link --scope user ${skip} \
          --name raft "$_raft_root/raft"
      '';

      installCuml = skip: ''
        raco pkg install --batch --deps fail --no-setup --link --scope user ${skip} \
          ${lib.concatMapStringsSep " " (p: "\"$PWD/${p}\"") cumlPackages}
      '';

      installRacketHome = ''
        export HOME=$TMPDIR/home
        export PLTUSERHOME=$TMPDIR/racket-home
        export CUML_NATIVE_LIB_PATH=${shim}
        mkdir -p $PLTUSERHOME
        ${stageNativeLibs shim}
        [ "$_stage_failed" = 0 ] || exit 1
        ${installThreading ""}
        ${installDocsDeps "--skip-installed"}
        ${installGlmnet ""}
        ${installRaft "$TMPDIR/rkt-raft" ""}
        ${installCuml ""}
        raco setup -j 4 --no-docs --pkgs raft-x86_64-linux raft datasets-core datasets-uci glmnet
      '';

      racketPackage = pkgs.stdenv.mkDerivation {
        pname = "rkt-cuml";
        inherit version;
        src = lib.cleanSource ./.;
        nativeBuildInputs = [
          racket
          pkgs.binutils
        ];
        buildInputs = [ shim ];
        buildPhase = ''
          runHook preBuild
          ${installRacketHome}
          bash scripts/pkg-deps.sh ${cumlPackageNames}
          runHook postBuild
        '';
        doCheck = true;
        checkPhase = ''
          runHook preCheck
          raco test --process --timeout 45 cuml-test cuml-glmnet-test
          raco make -v cuml-doc/cuml/scribblings/cuml.scrbl
          racket scripts/check-layout.rkt
          raco test scripts/check-bindings.rkt
          racket scripts/check-bindings.rkt
          raco test scripts/no-twin-copies-test.rkt scripts/no-noqa-test.rkt scripts/timed-tests-test.rkt
          runHook postCheck
        '';
        installPhase = "touch $out";
      };

      lineCount =
        pkgs.runCommand "rkt-cuml-line-count"
          {
            src = lib.cleanSource ./.;
          }
          ''
            failed=0
            while IFS= read -r file; do
              lines=$(wc -l < "$file")
              if [ "$lines" -gt 500 ]; then
                echo "ERROR: $file has $lines lines; the limit is 500" >&2
                failed=1
              fi
            done < <(find $src -type f \( -name '*.c' -o -name '*.h' -o -name '*.hpp' \
                       -o -name '*.cpp' -o -name '*.cu' -o -name '*.rkt' -o -name '*.scrbl' \))
            [ "$failed" = 0 ] || exit 1
            touch $out
          '';

      clangTidy = shim.overrideAttrs (old: {
        pname = "cumlrkt-clang-tidy";
        outputs = [ "out" ];
        nativeBuildInputs = old.nativeBuildInputs ++ [ pkgs.clang-tools ];
        cmakeFlags = [
          "-DBUILD_TESTING=ON"
          "-DCMAKE_CUDA_ARCHITECTURES=${cudaArchitectures}"
          "-DCUML_SOURCE_DIR=${cumlSrc}/cpp/src"
        ];
        buildPhase = ''
          runHook preBuild
          ${capJobs}
          cmake --build . --target tidy
          runHook postBuild
        '';
        doCheck = false;
        installPhase = "touch $out";
      });

      # The copy check expands every compared file's requires, so it needs the
      # packages' home, Resyntax for scripts/resyntax-rules*.rkt, and compiled
      # cuml packages: expanding them from source took the check past 2 hours.
      racketReview = pkgs.stdenv.mkDerivation {
        pname = "rkt-cuml-racket-review";
        inherit version;
        src = lib.cleanSource ./.;
        nativeBuildInputs = [ racket ];
        buildInputs = [ shim ];
        dontConfigure = true;
        buildPhase = ''
          runHook preBuild
          ${installRacketHome}
          raco pkg install --batch -j 4 --copy --no-docs --deps fail --scope user --skip-installed \
            ${racketTools.sources}/*/ ${racketTools.resyntaxSources}/*/
          raco pkg install --batch --no-docs --no-setup --deps fail --scope user \
            --link --name cuml-lint ./lint
          raco setup -j 4 --no-docs --pkgs cuml-lint ${cumlPackageNames}
          _review_start=$SECONDS
          bash scripts/review.sh
          echo "racket-review: setup ''${_review_start}s, review $((SECONDS - _review_start))s"
          runHook postBuild
        '';
        installPhase = "touch $out";
      };

      layout =
        pkgs.runCommand "rkt-cuml-layout"
          {
            src = lib.cleanSource ./.;
            nativeBuildInputs = [ racket ];
          }
          ''
            export HOME=$TMPDIR/home
            export PLTUSERHOME=$TMPDIR/racket-home
            ${installThreading ""}
            cp -r $src source
            chmod -R u+w source
            cd source
            raco test scripts/check-layout.rkt
            racket scripts/check-layout.rkt --deps-only --same-version \
              ${racketTools.sources}/threading-lib \
              ${raftInputs.rkt-polars.packages.${system}.racket-deps}/threading-lib
            diff -r -x compiled \
              ${racketTools.sources}/threading-lib \
              ${raftInputs.rkt-polars.packages.${system}.racket-deps}/threading-lib
            touch $out
          '';

      racketVersion =
        pkgs.runCommand "rkt-cuml-racket-version"
          {
            nativeBuildInputs = [ racket ];
          }
          ''
            have=$(racket -e '(display (version))')
            lowest=$(printf '%s\n%s\n' "$have" "${minRacketVersion}" | sort -V | head -1)
            if [ "$lowest" != "${minRacketVersion}" ]; then
              echo "ERROR: rkt-cuml needs Racket >= ${minRacketVersion}; nixpkgs pins $have" >&2
              exit 1
            fi
            touch $out
          '';

      grepGate =
        name: script:
        pkgs.runCommand "rkt-cuml-${name}"
          {
            src = lib.cleanSource ./.;
          }
          ''
            cd $src
            ${pkgs.bash}/bin/bash scripts/${script}
            touch $out
          '';

      racketGate =
        name: script:
        pkgs.runCommand "rkt-cuml-${name}"
          {
            src = lib.cleanSource ./.;
            nativeBuildInputs = [ racket ];
          }
          ''
            export HOME=$TMPDIR/home
            export PLTUSERHOME=$TMPDIR/racket-home
            cd $src
            ${pkgs.bash}/bin/bash scripts/${script}
            touch $out
          '';

      resyntaxSource = "https://github.com/bkc39/resyntax.git#${racketTools.resyntaxRev}";

      # PLTUSERHOME lives outside $PWD (raco refuses a --link target inside a
      # collects dir), one directory per checkout so worktrees never share
      # installed packages, and below it one home per rkt-raft, datasets and
      # tool pin:
      # every install skips what is installed, so a pin bump needs a fresh
      # home. Entering the shell deletes everything else under the checkout's
      # directory (old pins' homes), and every other entry of the cache root
      # but the directories of checkouts that still exist, which each record
      # their path in .checkout. A shell nested in one with another pin keeps
      # its parent's home, and ids that are not 12 hex digits (a failed hash)
      # delete nothing.
      racketHomeFor = raftSource: datasetsSource: toolsSource: glmnetSource: ''
        _cache_root="''${XDG_CACHE_HOME:-$HOME/.cache}/rkt-cuml-devshell"
        _checkout_id=$(printf '%s' "$PWD" | sha256sum | cut -c1-12)
        _pins_id=$(printf '%s\n%s\n%s\n%s' "${raftSource}" "${datasetsSource}" "${toolsSource}" "${glmnetSource}" | sha256sum | cut -c1-12)
        _checkout_homes="$_cache_root/$_checkout_id"
        _parent_home="''${PLTUSERHOME:-}"
        export PLTUSERHOME="$_checkout_homes/$_pins_id"
        _hex12='^[0-9a-f]{12}$'
        if ! [[ "$_checkout_id" =~ $_hex12 && "$_pins_id" =~ $_hex12 ]]; then
          echo "warning: could not hash the checkout or pins ('$_checkout_id', '$_pins_id'); not removing stale homes" >&2
        else
          for _entry in "$_cache_root"/* "$_cache_root"/.[!.]*; do
            _owner=$(cat "$_entry/.checkout" 2>/dev/null || true)
            if [ -e "$_entry" ] && [ "''${_entry##*/}" != "$_checkout_id" ] \
               && ! { [ -n "$_owner" ] && [ -d "$_owner" ]; }; then
              echo "Removing $_entry: its checkout ''${_owner:-(unrecorded)} is gone" >&2
              rm -rf -- "$_entry"
            fi
          done
          if [ "''${_parent_home%/*}" = "$_checkout_homes" ] && [ "$_parent_home" != "$PLTUSERHOME" ]; then
            echo "Nested in a shell using $_parent_home; not removing this checkout's other homes" >&2
          elif [ -d "$_checkout_homes" ]; then
            find "$_checkout_homes" -mindepth 1 -maxdepth 1 ! -name "$_pins_id" ! -name .checkout \
              -printf "Removing this checkout's stale home entry %p\n" -exec rm -rf -- {} +
          fi
          mkdir -p "$_checkout_homes"
          printf '%s\n' "$PWD" > "$_checkout_homes/.checkout"
        fi
        mkdir -p "$PLTUSERHOME"
      '';
      racketHome = racketHomeFor rkt-raft raftInputs.datasets-src racketTools.sources glmnet;
      testHomeKey =
        raft: datasets: tools: glmnet:
        lib.escapeShellArg (
          racketHomeFor "/nix/store/${raft}-rkt-raft" "/nix/store/${datasets}-datasets"
            "/nix/store/${tools}-tools"
            "/nix/store/${glmnet}-glmnet"
        );

      racketHomeKeys = pkgs.runCommand "rkt-cuml-racket-home-keys" { } ''
        export HOME=$TMPDIR/home
        export XDG_CACHE_HOME=$TMPDIR/cache
        root=$XDG_CACHE_HOME/rkt-cuml-devshell
        mkdir -p checkout-a checkout-b "$XDG_CACHE_HOME/other-tool/0123456789ab"
        home_in() (
          cd "$1"
          eval "$2" >&2
          printf '%s' "$PLTUSERHOME"
        )
        fail() { echo "$1" >&2; exit 1; }
        key_a=${testHomeKey "a" "a" "a" "a"}
        key_raft=${testHomeKey "b" "a" "a" "a"}
        key_datasets=${testHomeKey "a" "b" "a" "a"}
        key_tools=${testHomeKey "a" "a" "b" "a"}
        key_glmnet=${testHomeKey "a" "a" "b" "b"}

        pin_a=$(home_in checkout-a "$key_a")
        touch "$pin_a/stamp"
        again=$(home_in checkout-a "$key_a")
        [ "$pin_a" = "$again" ] || fail "PLTUSERHOME is not stable: $pin_a, $again"
        [ -f "$pin_a/stamp" ] || fail "re-entering a home emptied it"
        other=$(home_in checkout-b "$key_a")
        [ "$pin_a" != "$other" ] || fail "two checkouts share PLTUSERHOME $pin_a"
        mkdir -p "$(dirname "$pin_a")/.local/share/racket"
        touch "$(dirname "$pin_a")/.cuml-installed-0"

        raft_b=$(home_in checkout-a "$key_raft")
        [ "$pin_a" != "$raft_b" ] || fail "a rkt-raft pin bump keeps PLTUSERHOME $pin_a"
        [ ! -e "$pin_a" ] || fail "a rkt-raft pin bump leaves the old home $pin_a"
        datasets_b=$(home_in checkout-a "$key_datasets")
        [ "$raft_b" != "$datasets_b" ] && [ "$pin_a" != "$datasets_b" ] \
          || fail "a datasets pin bump keeps PLTUSERHOME $datasets_b"
        [ ! -e "$raft_b" ] || fail "a datasets pin bump leaves the old home $raft_b"
        tools_b=$(home_in checkout-a "$key_tools")
        [ "$datasets_b" != "$tools_b" ] && [ "$raft_b" != "$tools_b" ] && [ "$pin_a" != "$tools_b" ] \
          || fail "a tool pin bump keeps PLTUSERHOME $tools_b"
        [ ! -e "$datasets_b" ] || fail "a tool pin bump leaves the old home $datasets_b"
        glmnet_b=$(home_in checkout-a "$key_glmnet")
        [ "$tools_b" != "$glmnet_b" ] || fail "a glmnet pin bump keeps PLTUSERHOME $glmnet_b"
        [ ! -e "$tools_b" ] || fail "a glmnet pin bump leaves the old home $tools_b"
        tools_b=$(home_in checkout-a "$key_tools")
        [ ! -e "$glmnet_b" ] || fail "a glmnet pin change back leaves the old home $glmnet_b"

        [ "$(dirname "$pin_a")" = "$root/$(basename "$(dirname "$pin_a")")" ] \
          || fail "homes are not <checkout>/<pins> under $root: $pin_a"
        [ "$(dirname "$pin_a")" = "$(dirname "$tools_b")" ] || fail "one checkout's homes are not siblings"
        [ -d "$other" ] || fail "another checkout's home was deleted: $other"
        [ "$(ls -A "$(dirname "$pin_a")" | grep -vx .checkout)" = "$(basename "$tools_b")" ] \
          || fail "stale entries survive beside $tools_b: $(ls -A "$(dirname "$pin_a")")"
        [ -d "$XDG_CACHE_HOME/other-tool/0123456789ab" ] || fail "a directory outside $root was deleted"

        nested=$(PLTUSERHOME="$tools_b" home_in checkout-a "$key_a")
        [ "$nested" = "$pin_a" ] || fail "a nested shell's home is $nested, not $pin_a"
        [ -d "$tools_b" ] || fail "a nested shell deleted its parent shell's home $tools_b"

        mkdir -p checkout-gone
        gone=$(home_in checkout-gone "$key_a")
        rmdir checkout-gone
        mkdir -p "$root/0123456789ab/0123456789ab"
        touch "$root/notes"

        mkdir -p failing-hash
        printf '#!${pkgs.runtimeShell}\nexit 1\n' > failing-hash/sha256sum
        chmod +x failing-hash/sha256sum
        unhashed=$(
          set +e +o pipefail
          PATH="$PWD/failing-hash:$PATH" home_in checkout-a "$key_a"
        )
        [ -d "$other" ] || fail "a failed hash deleted another checkout's home $other (home $unhashed)"
        [ -d "$tools_b" ] && [ -d "$pin_a" ] || fail "a failed hash deleted this checkout's homes"
        [ -d "$gone" ] || fail "a failed hash deleted a removed checkout's home $gone"

        final=$(home_in checkout-a "$key_tools")
        [ ! -e "$(dirname "$gone")" ] || fail "a removed checkout's homes survive: $gone"
        [ ! -e "$root/0123456789ab" ] || fail "an unrecorded home from an older layout survives"
        [ ! -e "$root/notes" ] || fail "a stray entry of the cache root survives"
        [ -d "$other" ] || fail "a live checkout's home was deleted: $other"
        [ -d "$final" ] || fail "entering a shell deleted its own home $final"
        [ -d "$XDG_CACHE_HOME/other-tool/0123456789ab" ] || fail "a directory outside $root was deleted"
        echo "PLTUSERHOME per checkout and pins, old pins and removed checkouts deleted: $pin_a -> $raft_b -> $tools_b; $other"
        touch $out
      '';

      provisionLintedStamp =
        let
          fakeRaco = pkgs.writeShellScriptBin "raco" ''
            [ -z "''${FAKE_RACO_FAIL_ALL:-}" ] || exit 1
            if [ -n "''${FAKE_RACO_FAIL:-}" ]; then
              case " $* " in
                *" --name $FAKE_RACO_FAIL "*) exit 1 ;;
              esac
            fi
          '';
          fakeRacket = pkgs.writeShellScriptBin "racket" ''
            printf '%s' "$PLTUSERHOME/bin"
          '';
          fakeCp = pkgs.writeShellScriptBin "cp" ''
            case "$2" in
              ${rkt-raft} | ${rkt-raft}/.)
                if [ -n "''${FAKE_CP_INTERRUPT:-}" ]; then
                  mkdir -p "$3/raft"
                  exit 1
                fi
                if [ -n "''${FAKE_CP_RACE:-}" ]; then
                  mkdir -p "$FAKE_CP_RACE/raft-x86_64-linux"
                fi
                ;;
            esac
            exec ${pkgs.coreutils}/bin/cp "$@"
          '';
          infoFilesOnly = lib.fileset.toSource {
            root = ./.;
            fileset = lib.fileset.unions (map (p: ./. + "/${p}") infoFilePaths);
          };
          linted = pkgs.writeText "provision-linted" provisionLinted;
          defaultShell = pkgs.writeText "provision-default-shell" (defaultTools + defaultResyntax);
          ciTools' = pkgs.writeText "provision-ci-tools" ciTools;
          ciResyntax' = pkgs.writeText "provision-ci-resyntax" ciResyntax;
        in
        pkgs.runCommand "rkt-cuml-provision-linted-stamp" { } ''
          unset GITHUB_ACTIONS
          export PLTUSERHOME=$TMPDIR/home
          export PATH=${fakeRaco}/bin:${fakeRacket}/bin:${fakeCp}/bin:$PATH
          raft_root=$PLTUSERHOME/${baseNameOf (toString rkt-raft)}
          mkdir -p "$PLTUSERHOME"
          ${pkgs.coreutils}/bin/cp -r ${infoFilesOnly} checkout
          cd checkout
          fail() { echo "$1" >&2; exit 1; }
          partials() { find "$PLTUSERHOME" -maxdepth 1 -name "$(basename "$raft_root").partial.*" | wc -l; }
          provision() {
            rc=0
            env "$@" ${pkgs.runtimeShell} "$hook" || rc=$?
            stamps=$(find "$PLTUSERHOME" -maxdepth 1 -name "$stamp_glob" | wc -l)
          }

          hook=${linted}
          stamp_glob='.cuml-linked-*'

          provision FAKE_RACO_FAIL=glmnet
          [ "$rc" = 0 ] || fail "a failed step outside CI exits the shell hook ($rc)"
          [ "$stamps" = 0 ] || fail "a failed glmnet install left $stamps stamps"
          provision FAKE_RACO_FAIL=glmnet GITHUB_ACTIONS=true
          [ "$rc" != 0 ] || fail "a failed step in CI does not exit the shell hook"
          [ "$stamps" = 0 ] || fail "a failed glmnet install in CI left $stamps stamps"
          provision FAKE_CP_INTERRUPT=1
          [ "$stamps" = 0 ] || fail "an interrupted rkt-raft copy left $stamps stamps"
          [ ! -e "$raft_root" ] || fail "an interrupted rkt-raft copy is in place at $raft_root"
          [ "$(partials)" = 0 ] || fail "an interrupted rkt-raft copy left $(partials) $raft_root.partial.* copies"
          mkdir -p "$raft_root.partial.stale1/raft" "$raft_root.partial.fresh1/raft"
          touch -d '2 hours ago' "$raft_root.partial.stale1"
          provision FAKE_CP_RACE="$raft_root.partial"
          [ "$rc" = 0 ] || fail "a provisioning run racing another shell's copy exited $rc"
          [ "$stamps" = 1 ] || fail "a provisioning run racing another shell's copy left $stamps stamps, not 1"
          [ -f "$raft_root/raft/info.rkt" ] || fail "a copy racing another shell's left a partial rkt-raft at $raft_root"
          [ ! -e "$raft_root.partial.stale1" ] || fail "a stale $raft_root.partial.stale1 survives"
          [ -d "$raft_root.partial.fresh1" ] || fail "another shell's in-flight $raft_root.partial.fresh1 was deleted"
          [ "$(partials)" = 1 ] || fail "$(partials) $raft_root.partial.* copies, not just the in-flight one"
          rm -rf "$raft_root" "$raft_root.partial" "$raft_root.partial.fresh1" "$PLTUSERHOME"/$stamp_glob
          mkdir -p "$raft_root/raft-x86_64-linux"
          provision
          [ "$rc" = 0 ] || fail "a run over a root without raft exited $rc"
          [ "$stamps" = 1 ] || fail "a run over a root without raft left $stamps stamps, not 1"
          [ -f "$raft_root/raft/info.rkt" ] || fail "a run over a root without raft left no $raft_root/raft/info.rkt"
          provision
          [ "$stamps" = 1 ] || fail "a stamped run left $stamps stamps, not 1"

          hook=${defaultShell}
          stamp_glob='.*-installed-*'
          provision FAKE_RACO_FAIL_ALL=1 GITHUB_ACTIONS=true
          [ "$rc" = 0 ] || fail "a failed lint-tool or Resyntax install in CI exits the default shell ($rc)"
          [ "$stamps" = 0 ] || fail "a failed lint-tool or Resyntax install left $stamps stamps"
          hook=${ciTools'}
          provision FAKE_RACO_FAIL_ALL=1 GITHUB_ACTIONS=true
          [ "$rc" != 0 ] || fail "a failed lint-tool install in CI does not exit the .#ci shell"
          [ "$stamps" = 0 ] || fail "a failed lint-tool install in CI left $stamps stamps"
          hook=${ciResyntax'}
          provision FAKE_RACO_FAIL_ALL=1 GITHUB_ACTIONS=true
          [ "$rc" != 0 ] || fail "a failed Resyntax install in CI does not exit the .#ci shell"
          [ "$stamps" = 0 ] || fail "a failed Resyntax install in CI left $stamps stamps"
          echo "stamped writes a stamp only for a whole run and exits in CI only for a required step; rkt-raft is copied whole"
          touch $out
        '';

      # The body runs as a `set -e` subshell, never as a condition, so its
      # first failing step stops it; the stamp is written only if it exits 0.
      stamped =
        {
          name,
          id,
          message,
          body,
          required ? true,
        }:
        ''
          _stamp="$PLTUSERHOME/.${name}-$(${id})"
          if [ ! -f "$_stamp" ]; then
            echo "${message} into $PLTUSERHOME"
            rm -f "$PLTUSERHOME"/.${name}-* 2>/dev/null || true
            (
              set -e
              ${body}
            )
            if [ "$?" = 0 ]; then
              touch "$_stamp"
            else
              echo "FAILED: ${message}; not stamped, so the next shell entry retries" >&2
              ${lib.optionalString required ''[ -z "''${GITHUB_ACTIONS:-}" ] || exit 1''}
            fi
          fi
        '';

      infoFilePaths = map (p: "${p}/info.rkt") cumlPackages;

      infoFiles = lib.concatStringsSep " " infoFilePaths;

      provisionRacket = ''
        export CUML_NATIVE_LIB_PATH=${shim}
        ${stageNativeLibs shim}
        if [ "$_stage_failed" != 0 ]; then
          echo "  *** a cuML shim was NOT staged; cuml will load a stale shim or none." >&2
        fi
        ${stamped {
          name = "cuml-installed";
          id = "printf '%s\\n' ${shim} | cat - ${infoFiles} | sha256sum | cut -c1-16";
          message = "Installing raft and the cuml packages (link mode)";
          body = ''
            ${installThreading "--skip-installed"}
            ${installDocsDeps "--skip-installed"}
            ${installGlmnet "--skip-installed"}
            ${installRaft "$PLTUSERHOME/${baseNameOf (toString rkt-raft)}" "--skip-installed"}
            ${installCuml "--skip-installed"}
            RAFT_KMEANS_CANARY=${raft.kmeans-canary}/lib/libkmeans_canary.so \
              raco setup -j 4 --pkgs raft-x86_64-linux raft datasets-core datasets-uci threading-doc
            raco setup -j 4 --no-docs --pkgs glmnet
            raco setup -j 4 --no-docs --pkgs ${cumlPackageNames}
          '';
        }}
        export RAFT_NATIVE_LIB_PATH=${raft.shim}
        export GLMNET_NATIVE_LIB_PATH=${glmnetNative}
      '';

      provisionLinted = stamped {
        name = "cuml-linked";
        id = "cat ${infoFiles} | sha256sum | cut -c1-16";
        message = "Linking raft and the cuml packages for Resyntax (no native libraries)";
        body = ''
          ${installThreading "--skip-installed"}
          ${installDocsDeps "--skip-installed"}
          ${copyGlmnet "--skip-installed"}
          ${linkRaft "$PLTUSERHOME/${baseNameOf (toString rkt-raft)}" "--skip-installed"}
          ${installCuml "--skip-installed"}
          raco setup -j 4 --no-docs --pkgs raft-x86_64-linux raft datasets-core datasets-uci glmnet \
            ${cumlPackageNames}
        '';
      };

      provisionTools =
        { required }:
        stamped {
          inherit required;
          name = "tools-installed";
          id = "printf '%s' '${racketTools.sources}' | sha256sum | cut -c1-16";
          message = "Installing raco fmt, raco review and cuml-lint";
          body = ''
            raco pkg install --batch -j 4 --copy --no-docs --scope user --skip-installed \
              ${racketTools.sources}/*/
            raco pkg install --batch -j 4 --no-docs --scope user --skip-installed \
              --link --name cuml-lint "$PWD/lint"
          '';
        };

      defaultTools = provisionTools { required = false; };

      ciTools = provisionTools { required = true; };

      defaultResyntax = provisionResyntax { required = false; };

      ciResyntax = provisionResyntax { required = true; };

      provisionResyntax =
        { required }:
        stamped {
          inherit required;
          name = "resyntax-installed";
          id = "printf '%s' '${resyntaxSource}' | sha256sum | cut -c1-16";
          message = "Installing Resyntax";
          body = ''
            raco pkg install --batch -j 4 --auto --no-docs --scope user \
              --skip-installed "${resyntaxSource}"
            raco pkg update --batch --auto --update-deps --no-docs \
              --scope user "${resyntaxSource}"
          '';
        }
        + ''
          export PATH="$(racket -e '(require setup/dirs)(display (path->string (find-user-console-bin-dir)))'):$PATH"
        '';

      # The host's ~/.bashrc puts CUDA 11.7 on LD_LIBRARY_PATH, where it would
      # shadow the CUDA 13 libraries. The host has no /run/opengl-driver, so
      # the driver's own libraries are linked into .cuda-driver/ instead.
      gpuHook = ''
        _filtered=""
        IFS=: read -ra _entries <<< "''${LD_LIBRARY_PATH:-}"
        for _e in "''${_entries[@]}"; do
          case "$_e" in
            ""|/usr/local/cuda*) ;;
            *) _filtered="''${_filtered:+$_filtered:}$_e" ;;
          esac
        done
        _drv_farm="$PWD/.cuda-driver"
        rm -rf "$_drv_farm"; mkdir -p "$_drv_farm"
        # The driver opens its own libnvidia-gpucomp.so.<version> to finalise
        # the kernels cuVS links at run time.
        _gpucomp=$(/sbin/ldconfig -p 2>/dev/null \
                     | grep -oE 'libnvidia-gpucomp\.so\.[0-9.]+' | head -1)
        for _l in libcuda.so.1 libnvidia-ml.so.1 libnvidia-ptxjitcompiler.so.1 \
                  "''${_gpucomp:-libnvidia-gpucomp.so}"; do
          _p=$(/sbin/ldconfig -p 2>/dev/null | grep -F "$_l (libc6,x86-64" \
                 | grep -oE '/[^ ]+' | head -1)
          if [ -n "$_p" ]; then
            ln -sf "$_p" "$_drv_farm/$_l"
          else
            echo "WARNING: $_l not found via ldconfig; GPU tests will skip" >&2
          fi
        done
        export LD_LIBRARY_PATH="$_drv_farm:${
          # math/bigfloat (the logistic check oracle) dlopens gmp and mpfr.
          lib.makeLibraryPath [
            pkgs.gmp
            pkgs.mpfr
          ]
        }''${_filtered:+:$_filtered}"
        export CUML_CUDA_DRIVER_PATH="$_drv_farm"
        export CUML_SHIM_TESTS="${shim.tests}/bin"
        export CUML_SHIM_SANITIZED_TESTS="${shimSanitizers.tests}/bin"
        export CUML_SHIM_PROBE="${shim.tests}/lib/libcumlrkt_probe.so"
        export CUML_ASAN_OPTIONS="${sanitizerOptions.asan}"
        export CUML_UBSAN_OPTIONS="${sanitizerOptions.ubsan}"
        export RAFT_SHIM_PROBE="${raft.shim.tests}/lib/libraftrkt_probe.so"
        export CUML_RAPIDS_PREFIX="${rapids}"
        export CMAKE_BUILD_PARALLEL_LEVEL=${toString buildJobs}
      '';

      inCheckout = body: ''
        if [ -f cuml-core-lib/info.rkt ]; then
          ${body}
        else
          echo "rkt-cuml: enter the shell from the checkout's root; nothing was provisioned" >&2
        fi
      '';
    in
    {
      packages.${system} = {
        default = racketPackage;
        racket = racketPackage;
        inherit shim;
        copy-native-libs = pkgs.writeShellApplication {
          name = "copy-native-libs";
          runtimeInputs = [
            pkgs.coreutils
            pkgs.diffutils
          ];
          text = ''
            if [ ! -f cuml-core-lib/info.rkt ]; then
              echo "copy-native-libs: run from the root of an rkt-cuml checkout" >&2
              exit 1
            fi
            ${stageNativeLibs shim}
            [ "$_stage_failed" = 0 ] || exit 1
            ls -la ${lib.concatMapStringsSep " " (f: "\"$PWD/cuml-${f}-lib/cuml/${f}/native-libs\"") families}
          '';
        };
      };

      apps.${system}.copy-native-libs = {
        type = "app";
        program = "${self.packages.${system}.copy-native-libs}/bin/copy-native-libs";
        meta.description = "Stage the nix-built cuML shims into each family's native-libs";
      };

      checks.${system} = {
        inherit shim layout;
        shim-sanitizers = shimSanitizers;
        racket-home-keys = racketHomeKeys;
        provision-linted-stamp = provisionLintedStamp;
        racket = racketPackage;
        racket-review = racketReview;
        formatting = treefmtEval.config.build.check self;
        clang-tidy = clangTidy;
        line-count = lineCount;
        racket-version = racketVersion;
        no-syntax-rule = grepGate "no-syntax-rule" "no-syntax-rule.sh";
        no-raw-malloc = grepGate "no-raw-malloc" "no-raw-malloc.sh";
        no-noqa = grepGate "no-noqa" "no-noqa.sh";
        no-twin-copies = grepGate "no-twin-copies" "no-twin-copies.sh";
        no-positional-access = racketGate "no-positional-access" "no-positional-access.sh";
        gpu-suite-signals = grepGate "gpu-suite-signals" "gpu-suite-signals.sh";
        gate-constants = grepGate "gate-constants" "gate-constants.sh";
      };

      devShells.${system} = {
        default = pkgs.mkShell {
          packages = [
            racket
            pythonEnv
            rapids
            raft.shim
            raft.raft-dev
            ensembleDeps.treelite
            ensembleDeps.nvforest-headers
            pkgs.binutils
            pkgs.clang-tools
            pkgs.cmake
            pkgs.gtest
            pkgs.ninja
            cudaPackages.cuda_nvcc
            cudaPackages.cuda_sanitizer_api
            treefmtEval.config.build.wrapper
          ]
          ++ cudaDevLibs;
          CUML_SOURCE_DIR = "${cumlSrc}/cpp/src";
          shellHook = inCheckout (gpuHook + racketHome + provisionRacket + defaultTools + defaultResyntax);
        };

        ci = pkgs.mkShell {
          packages = [ racket ];
          shellHook = inCheckout (racketHome + provisionLinted + ciTools + ciResyntax);
        };
      };

      formatter.${system} = treefmtEval.config.build.wrapper;
    };
}
