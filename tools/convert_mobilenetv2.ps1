$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$mnnSource = Join-Path $repoRoot "build-a2core\_deps\mnn-src"
$converterBuild = Join-Path $repoRoot "build-mnn-converter"
$converter = Join-Path $converterBuild "MNNConvert.exe"
$sourceModel = Join-Path $repoRoot "third_party\onnx\mobilenetv2.onnx"
$outputModel = Join-Path $repoRoot "build\mobilenetv2.mnn"

if (!(Test-Path (Join-Path $mnnSource "CMakeLists.txt"))) {
    throw "Run the Android CMake configure first to fetch MNN."
}
if (!(Test-Path $sourceModel)) {
    throw "ONNX model not found: $sourceModel"
}

& cmake -S $mnnSource -B $converterBuild -G Ninja `
    -DMNN_BUILD_CONVERTER=ON `
    -DMNN_BUILD_TOOLS=OFF `
    -DMNN_OPENCL=OFF `
    -DMNN_BUILD_SHARED_LIBS=OFF `
    -DMNN_WIN_RUNTIME_MT=ON `
    -DMNN_SEP_BUILD=OFF
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

& cmake --build $converterBuild --target MNNConvert
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outputModel) |
    Out-Null
& $converter -f ONNX --modelFile $sourceModel --MNNModel $outputModel `
    --bizCode MobileNetV2
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Created $outputModel"
