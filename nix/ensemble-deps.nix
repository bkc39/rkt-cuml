# The two libraries a tree ensemble crosses. Treelite must be the exact version
# libcuml is built with: a `treelite::Model` handle passes between the two
# copies, so its class layout must match (#196). The wheel's library comes from
# libcuml's own toolset; the wheel has no headers, so they are the same tag's.
# nvForest's library is in the RAPIDS set, which drops the wheel's headers.
{
  lib,
  stdenv,
  runCommand,
  fetchFromGitHub,
  fetchurl,
  autoPatchelfHook,
  unzip,
  libnvforest,
}:

let
  version = "4.8.1";
  source = fetchFromGitHub {
    owner = "dmlc";
    repo = "treelite";
    rev = "79c2fe214fd0619e39ee6b915a64c49389e625c5";
    hash = "sha256-7Rsz8kuwUpvmeASkrHHwPXJ+rG7o3TxkmMuaPTnBBdk=";
  };
in
{
  treelite = stdenv.mkDerivation {
    pname = "treelite";
    inherit version;
    src = fetchurl {
      url = "https://files.pythonhosted.org/packages/d9/bd/bdf98128649f8ec31eca6608d7a6873e8f614bdbd30daee83e5d052112fa/treelite-${version}-py3-none-manylinux_2_28_x86_64.whl";
      sha256 = "fc63ee75e5b262a8b68cb141af169daf702f6da96fc0c661795c49ac75a04607";
    };
    nativeBuildInputs = [
      unzip
      autoPatchelfHook
    ];
    buildInputs = [ stdenv.cc.cc.lib ];
    unpackPhase = ''
      runHook preUnpack
      unzip -q "$src" -d wheel
      runHook postUnpack
    '';
    dontConfigure = true;
    dontBuild = true;
    installPhase = ''
      runHook preInstall
      mkdir -p $out/lib $out/include $out/share/licenses/treelite
      install -m 0755 wheel/treelite/lib/libtreelite.so wheel/treelite.libs/*.so* $out/lib/
      cp -r ${source}/include/treelite $out/include/
      chmod u+w $out/include/treelite
      substitute ${source}/cmake/version.h.in $out/include/treelite/version.h \
        ${lib.concatStringsSep " " (
          lib.zipListsWith (part: n: "--subst-var-by treelite_VERSION_${part} ${n}") [
            "MAJOR"
            "MINOR"
            "PATCH"
          ] (lib.splitVersion version)
        )}
      grep -qF 'project(treelite LANGUAGES CXX C VERSION ${version})' ${source}/CMakeLists.txt \
        || { echo "the pinned Treelite source is not version ${version}" >&2; exit 1; }
      cp ${source}/LICENSE $out/share/licenses/treelite/
      runHook postInstall
    '';
    dontStrip = true;
  };

  nvforest-headers =
    runCommand "nvforest-headers-${libnvforest.version}" { nativeBuildInputs = [ unzip ]; }
      ''
        unzip -q ${libnvforest.src} 'libnvforest/include/nvforest/*' -d wheel
        mkdir -p $out
        mv wheel/libnvforest/include $out/
      '';
}
