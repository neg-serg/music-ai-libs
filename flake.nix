{
  description = "music-ai-libs — payload libraries for the music-AI launchers";

  # The host flake (/etc/nixos) calls `package.nix` through `final.callPackage`
  # against its own package set; this pin only decides what `nix build` and
  # `nix flake check` do here.
  # Pinned to the rev the host runs, so `nix build` here reuses the same
  # package set (the host calls `package.nix` through callPackage).
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/113c61690ba6e41a3ad5d24e97c0e34f87667543";

  outputs =
    { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      packages = forAllSystems (pkgs: {
        default = pkgs.callPackage ./package.nix { };
      });

      checks = forAllSystems (pkgs: {
        build = self.packages.${pkgs.stdenv.hostPlatform.system}.default;
        # Stdlib-only at import time by design — the heavy wheels live in the
        # venv and load inside the functions that need them — so the suite runs
        # without torch, a model or a GPU.
        unit = pkgs.runCommand "music-ai-libs-tests" { nativeBuildInputs = [ pkgs.python3 ]; } ''
          cp -r ${self} src
          cd src
          python3 -m unittest discover -v
          touch $out
        '';
      });

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [
            pkgs.python3
            pkgs.nixfmt
          ];
        };
      });

      formatter = forAllSystems (pkgs: pkgs.nixfmt);
    };
}
