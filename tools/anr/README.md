# Build the ANR frame generation runtime

The FSR 4 launcher imports a finished FG-V.B20 runtime folder. Build it once
on a Mac, then import the entire folder. Only the build step needs developer
tools. Keep the generated model files and shaders local.

## 1. Get the inputs

- Use the project checkout containing this README. Open Terminal at the
  repository root, where you can see the tools and src directories.
  https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos
- Download **anr-fg-V.B20-addon.zip** from the FG-V.B20 release assets.
  Save it in Downloads and leave it zipped.
  https://github.com/apex-compute/ANR/releases/tag/FG-V.B20

## 2. Check the build tools

Use Python 3.9 or later and full Xcode 26 or later. Open Xcode once to finish
setup. Install missing command-line dependencies with Homebrew (https://brew.sh).

```sh
brew install spirv-cross zstd
xcodebuild -showComponent MetalToolchain
```

If the Metal Toolchain is missing, run the following command.

```sh
xcodebuild -downloadComponent MetalToolchain
```

If the status is already installed, try the build first. The script checks
for a working compiler and linker even when Xcode has cached an old tool path.

## 3. Build the folder

Run this command from the repository root.

```sh
python3 tools/anr/prepare.py --addon "$HOME/Downloads/anr-fg-V.B20-addon.zip" --output out/anr_runtime_v20
```

If your browser extracted the ZIP, pass the path of the extracted add-on
folder after `--addon`. The output directory must be new. To rebuild without
overwriting an earlier result, choose a different output name.

A successful build prints the output path and a kernel count. The folder
contains manifest.json, kernels.metallib, program files and weights for
three color formats. The additional kernels_mpp.metallib is optional.

```sh
open -R out/anr_runtime_v20
```

## 4. Import into FSR 4

1. Choose **MetalFX Overrides → Set Up ANR… → Import Runtime Folder…**.
2. Select **anr_runtime_v20** itself. The launcher looks for manifest.json
   directly inside the selected folder, validates the files and saves a
   local copy under `~/Library/Application Support/fsr4-native-macos/ANR`.
   The launcher no longer needs the output folder after import.
3. Choose ANR 2× or experimental ANR 3× under Frame Generation. Restart the
   game and enable frame generation in its graphics settings.

The game or compatibility layer must request MetalFX frame interpolation.
Choose **Use system default** to return to Apple's implementation.
