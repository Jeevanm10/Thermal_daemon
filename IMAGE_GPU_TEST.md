# MobileNetV2 image inference with MNN OpenCL

The host preprocessor applies five variants to every supported image in `imgs/`:
original, grayscale, reduced brightness, increased contrast, and sharpened.
It saves viewable PNGs under `filtered_images/` and matching 224x224 model input
tensors beside them. MobileNetV2 is a classifier, so its outputs are class
scores rather than generated images.

## Prepare inputs and convert the model

Generate the image inputs from the repository root:

```powershell
python -m pip install Pillow
python tools\prepare_images.py --output build\thermal_inputs
```

The `.tensor` files are raw little-endian float32 NCHW values, with RGB values
scaled to `[-1, 1]`. The source model is
`third_party\onnx\mobilenetv2.onnx`; keep its companion `.onnx.data` file beside
it when converting. MNN needs its own `.mnn` model file, so build the host
converter from the MNN source fetched by the Android CMake configure. Run the
included helper:

```powershell
.\tools\convert_mobilenetv2.ps1
```

It builds the host-side `MNNConvert` tool and writes `build\mobilenetv2.mnn`.
Check that conversion preserves the model's `[-1, 1]` input preprocessing and
produces float32 output. The daemon accepts inputs shaped `[1,224,224,3]`
(NHWC) or `[1,3,224,224]` (NCHW), and rearranges the prepared tensors when the
model uses NHWC.

## Build for Samsung A2 Core

An Android NDK and CMake are required. On the first configure, CMake fetches
MNN 3.2.0 and builds it with its OpenCL backend enabled; you do not need to
install MNN on the phone or add it as a separate Android framework:

```powershell
cmake -S . -B build-a2core -G Ninja `
  -DCMAKE_TOOLCHAIN_FILE="$env:ANDROID_NDK_HOME\build\cmake\android.toolchain.cmake" `
  -DANDROID_ABI=armeabi-v7a `
  -DANDROID_PLATFORM=android-24 `
  -DBUILD_FOR_SAMSUNG_A2_CORE=ON
cmake --build build-a2core
```

MNN is built into `libMNN.so`, which CMake copies beside the daemon. The
OpenCL backend is configured to use the phone's vendor driver through dynamic
loading; no separate OpenCL SDK or driver is bundled. The A2 Core firmware must
provide a compatible OpenCL implementation. If it does not, OpenCL session
creation will fail and the daemon will refuse to start its normal GPU-first
run. The daemon also checks that MNN reports OpenCL as the session's primary
backend before accepting the session.

## Run on the phone

```powershell
adb push build-a2core\thermal_daemon /data/local/tmp/thermal_daemon
adb push build-a2core\libMNN.so /data/local/tmp/libMNN.so
adb push build\mobilenetv2.mnn /data/local/tmp/mobilenetv2.mnn
adb push build\thermal_inputs /data/local/tmp/thermal_inputs
adb push "$env:ANDROID_NDK_HOME\toolchains\llvm\prebuilt\windows-x86_64\sysroot\usr\lib\arm-linux-androideabi\libc++_shared.so" /data/local/tmp/
adb shell chmod +x /data/local/tmp/thermal_daemon
adb shell "cd /data/local/tmp; LD_LIBRARY_PATH=/data/local/tmp ./thermal_daemon"
```

The daemon starts with MNN OpenCL as its primary backend. Thermal protection
still switches the entire session to CPU at the configured critical threshold
and restores OpenCL after recovery. Results are written to
`/data/local/tmp/thermal_results.csv`.

MNN can still execute individual operators on CPU if the OpenCL backend does
not implement them; its public session API does not provide a switch that
guarantees every operator runs on GPU. Check the startup logs and use
device-side profiling to verify per-operator placement. A working OpenCL
runtime is also required; no software setting can add missing GPU driver
support to the phone.

## Backend-switch benchmark

The benchmark runs three full passes (OpenCL GPU, CPU, then OpenCL GPU):

```powershell
adb shell "cd /data/local/tmp; LD_LIBRARY_PATH=/data/local/tmp ./thermal_daemon --benchmark /data/local/tmp/thermal_inputs"
adb pull /data/local/tmp/thermal_benchmark_results.csv .
```

It verifies that the requested primary-backend transitions succeeded and that
inference produced outputs. It does not prove that every operator ran on GPU;
use device-side profiling for that.
