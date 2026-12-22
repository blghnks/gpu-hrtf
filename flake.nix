{
  description = "GPU-accelerated acoustic BEM HRTF simulator";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
      pkgsFor = system: import nixpkgs { inherit system; };

      mkPackage = pkgs:
        let
          workspaceManifest = (builtins.fromTOML (builtins.readFile ./Cargo.toml)).workspace.package;
          cliManifest = (builtins.fromTOML (builtins.readFile ./crates/hrtf-cli/Cargo.toml)).package;
        in
        pkgs.rustPlatform.buildRustPackage {
          pname = cliManifest.name;
          version = workspaceManifest.version;
          src = pkgs.lib.cleanSource ./.;
          cargoLock.lockFile = ./Cargo.lock;

          nativeBuildInputs = [
            pkgs.pkg-config
            pkgs.shaderc
          ];

          buildInputs = [
            pkgs.netcdf
            pkgs.hdf5
            pkgs.vulkan-loader
          ];

          NETCDF_DIR = "${pkgs.netcdf}";

          postFixup = ''
            patchelf --add-rpath ${pkgs.lib.makeLibraryPath [ pkgs.vulkan-loader ]} $out/bin/gpu-hrtf
          '';

          meta = with pkgs.lib; {
            description = "GPU-accelerated Helmholtz BEM simulator for HRTF/HRIR SOFA generation";
            platforms = platforms.linux;
            mainProgram = "gpu-hrtf";
          };
        };
    in
    {
      overlays.default = final: _prev: {
        gpu-hrtf = mkPackage final;
      };

      packages = forAllSystems (system:
        let
          pkgs = pkgsFor system;
          pkg = mkPackage pkgs;
        in
        {
          gpu-hrtf = pkg;
          default = pkg;
        });

      apps = forAllSystems (system: {
        default = {
          type = "app";
          program = "${self.packages.${system}.default}/bin/gpu-hrtf";
          meta = {
            description = "GPU-accelerated Helmholtz BEM simulator for HRTF/HRIR SOFA generation";
          };
        };
      });

      checks = forAllSystems (system:
        let
          pkgs = pkgsFor system;
        in
        {
          gpu-hrtf = self.packages.${system}.default;
          fmt = pkgs.runCommand "gpu-hrtf-fmt" { nativeBuildInputs = [ pkgs.rustfmt pkgs.cargo ]; } ''
            cd ${self}
            cargo fmt --all -- --check
            touch $out
          '';
        });

      devShells = forAllSystems (system:
        let
          pkgs = pkgsFor system;
          pythonEnv = pkgs.python3.withPackages (ps: [
            ps.numpy
            ps.scipy
            ps.netcdf4
          ]);
          runtimeLibs = pkgs.lib.makeLibraryPath [
            pkgs.vulkan-loader
            pkgs.netcdf
            pkgs.hdf5
            pkgs.libmysofa
          ];
        in
        {
          default = pkgs.mkShell {
            packages = [
              pkgs.rustc
              pkgs.cargo
              pkgs.clippy
              pkgs.rustfmt
              pkgs.rust-analyzer
              pkgs.pkg-config
              pkgs.shaderc
              pkgs.spirv-tools
              pkgs.vulkan-headers
              pkgs.vulkan-loader
              pkgs.vulkan-tools
              pkgs.vulkan-validation-layers
              pkgs.netcdf
              pkgs.hdf5
              pkgs.libmysofa
              pkgs.gcc
              pkgs.gnumake
              pythonEnv
            ];

            VK_LAYER_PATH = "${pkgs.vulkan-validation-layers}/share/vulkan/explicit_layer.d";
            RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";
            LD_LIBRARY_PATH = "${runtimeLibs}:/run/opengl-driver/lib";
          };
        });
    };
}
