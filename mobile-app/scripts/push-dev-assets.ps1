# Pushes Phase 1 prices.sqlite + Phase 2/3 smoke (or Colab-trained) models & USearch indexes
# into the debug app's private files/mtg_assets/ directory (fast ext4 mmap, zero network!).
param(
  [string]$Adb = "D:\dev\android-sdk\platform-tools\adb.exe",
  [string]$Pkg = "com.mtgscanner.app",
  [string]$PricesDb = "D:\dev\mtg-scanner\data-pipeline\dist\prices.sqlite",
  [string]$Detector = "D:\dev\mtg-scanner\mobile-app\assets\models\detector_yolox_quad_int8.tflite",
  [string]$Embedder = "D:\dev\mtg-scanner\mobile-app\assets\models\embedder_mobilenetv3_int8.tflite",
  [string]$BaseIndex = "D:\dev\mtg-scanner\ml-training\tmp\phase3_smoke\index\catalog_base.usearch",
  [string]$DeltaIndex = "D:\dev\mtg-scanner\ml-training\tmp\phase3_smoke\index\catalog_delta.usearch"
)

$tmpRemote = "/data/local/tmp/mtg_assets"
& $Adb shell "mkdir -p $tmpRemote" | Out-Null

function Push-Asset([string]$localPath, [string]$remoteName) {
  if (Test-Path $localPath) {
    Write-Host "Pushing $remoteName..."
    & $Adb push $localPath "$tmpRemote/$remoteName"
    & $Adb shell "run-as $Pkg mkdir -p files/mtg_assets"
    & $Adb shell "run-as $Pkg cp $tmpRemote/$remoteName files/mtg_assets/$remoteName"
  } else {
    Write-Host "Skipping missing optional asset: $localPath"
  }
}

Push-Asset $PricesDb "prices.sqlite"
Push-Asset $Detector "detector_yolox_quad_int8.tflite"
Push-Asset $Embedder "embedder_mobilenetv3_int8.tflite"
Push-Asset $BaseIndex "catalog_base.usearch"
Push-Asset $DeltaIndex "catalog_delta.usearch"

& $Adb shell "run-as $Pkg ls -lh files/mtg_assets"
