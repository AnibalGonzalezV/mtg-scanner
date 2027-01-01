# Pushes real prices.sqlite, trained .tflite models, and catalog_base.usearch (index-2026-Q4)
# into the debug app's private files/mtg_assets/ directory (fast ext4 mmap, zero network!).
# Removes any stale smoke catalog_delta.usearch when no real delta file is passed.
param(
  [string]$Adb = "D:\dev\android-sdk\platform-tools\adb.exe",
  [string]$Pkg = "com.mtgscanner.app",
  [string]$PricesDb = "D:\dev\mtg-scanner\mobile-app\assets\data\prices.sqlite",
  [string]$Detector = "D:\dev\mtg-scanner\mobile-app\assets\models\detector_yolox_quad_int8.tflite",
  [string]$Embedder = "D:\dev\mtg-scanner\mobile-app\assets\models\embedder_mobilenetv3_int8.tflite",
  [string]$BaseIndex = "D:\dev\mtg-scanner\mobile-app\assets\data\catalog_base.usearch",
  [string]$DeltaIndex = ""
)

$tmpRemote = "/data/local/tmp/mtg_assets"
& $Adb shell "mkdir -p $tmpRemote" | Out-Null
& $Adb shell "run-as $Pkg mkdir -p files/mtg_assets" | Out-Null

function Push-Asset([string]$localPath, [string]$remoteName) {
  if ($localPath -and (Test-Path $localPath)) {
    Write-Host "Pushing $remoteName..."
    & $Adb push $localPath "$tmpRemote/$remoteName"
    & $Adb shell "run-as $Pkg cp $tmpRemote/$remoteName files/mtg_assets/$remoteName"
  } else {
    Write-Host "Skipping missing optional asset: $localPath"
  }
}

Push-Asset $PricesDb "prices.sqlite"
Push-Asset $Detector "detector_yolox_quad_int8.tflite"
Push-Asset $Embedder "embedder_mobilenetv3_int8.tflite"
Push-Asset $BaseIndex "catalog_base.usearch"

if ($DeltaIndex -and (Test-Path $DeltaIndex)) {
  Push-Asset $DeltaIndex "catalog_delta.usearch"
} else {
  Write-Host "Removing stale catalog_delta.usearch from device (no real delta passed)..."
  & $Adb shell "run-as $Pkg rm -f files/mtg_assets/catalog_delta.usearch"
  & $Adb shell "rm -f $tmpRemote/catalog_delta.usearch"
}

& $Adb shell "run-as $Pkg ls -lh files/mtg_assets"
