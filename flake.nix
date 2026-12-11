{
  description = "Zword: reverse engineering engine for AI agents (CLI and MCP server)";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = {
    self,
    nixpkgs,
  }: let
    inherit (nixpkgs) lib;
    forAllSystems = lib.genAttrs ["x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin"];
    pkgsFor = system: nixpkgs.legacyPackages.${system};
  in {
    packages = forAllSystems (system: let
      pkgs = pkgsFor system;
    in {
      zword = pkgs.rustPlatform.buildRustPackage {
        pname = "zword";
        version = (lib.importTOML ./Cargo.toml).package.version;
        src = self;
        cargoLock.lockFile = ./Cargo.lock;

        # Only the two user-facing executables, as in docs/install.md.
        cargoBuildFlags = ["--bin" "zword" "--bin" "zword-mcp"];
        # The Nix source has no .git, so build.rs reads the commit from here.
        ZWORD_BUILD_COMMIT = self.rev or self.dirtyRev or "unknown";

        # limit: the test suite needs CI fixtures and runs for a long time; CI runs it with cargo test.
        doCheck = false;

        meta = {
          description = "Fast, low-resource reverse engineering engine for agents";
          homepage = "https://github.com/sai2fast/zword";
          license = lib.licenses.asl20;
          mainProgram = "zword";
        };
      };
      default = self.packages.${system}.zword;
    });

    overlays.default = final: _: {zword = self.packages.${final.stdenv.hostPlatform.system}.zword;};

    devShells = forAllSystems (system: let
      pkgs = pkgsFor system;
    in {
      default = pkgs.mkShell {
        inputsFrom = [self.packages.${system}.zword];
        packages = with pkgs; [clippy rustfmt rust-analyzer python3];
        RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";
      };
    });
  };
}
