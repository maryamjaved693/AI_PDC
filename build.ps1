# Compiles sketch.ino + model.h for ESP32 DevKit V1 with arduino-cli and writes build/sketch.ino.bin|elf
# (the files wokwi.toml points at). Arduino tooling wants a folder named like the sketch, so we stage a copy.
# Prerequisites (once):  arduino-cli core update-index ; arduino-cli core install esp32:esp32
param([string]$ArduinoCli = "arduino-cli")

$ErrorActionPreference = "Stop"
$root  = $PSScriptRoot
$stage = Join-Path $env:TEMP "smart_parking_build\sketch"
Remove-Item (Split-Path $stage) -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item (Join-Path $root "sketch.ino"), (Join-Path $root "model.h") $stage

& $ArduinoCli compile --fqbn esp32:esp32:esp32doit-devkit-v1 --output-dir (Join-Path $root "build") $stage
if ($LASTEXITCODE -ne 0) { throw "Compile failed" }
Write-Host "Build OK -> $(Join-Path $root 'build')"
