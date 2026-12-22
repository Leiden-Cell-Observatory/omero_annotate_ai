# Build dist\OMERO-Annotate-Setup.exe: uv, the lock file and the app's wheel in one
# Inno Setup program. Needs Inno Setup 6.3 or later:
#     installer\build-windows.ps1 [-Iscc "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"]
param(
    [string]$Iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # the progress bar makes downloads slow
$UvVersion = "0.11.32"
$UvSum = "acfde570451cfdb8689fa159a138ee805ba4e241c466432750302c86254b0984"

$stage = Join-Path $PSScriptRoot "stage"
Remove-Item $stage -Recurse -Force -ErrorAction SilentlyContinue
New-Item $stage -ItemType Directory | Out-Null

$zip = Join-Path ([IO.Path]::GetTempPath()) "uv-$UvVersion.zip"
Invoke-WebRequest -UseBasicParsing -OutFile $zip `
    "https://releases.astral.sh/github/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $UvSum) { throw "The download of uv is damaged." }
Expand-Archive $zip (Join-Path $stage "uv") -Force
Move-Item (Join-Path $stage "uv\uv.exe") $stage
Remove-Item (Join-Path $stage "uv") -Recurse

$root = Split-Path $PSScriptRoot
git -C $root rev-parse HEAD | Set-Content -Encoding ascii "$root\src\omero_annotate_ai\COMMIT"  # sets say what made them
& "$stage\uv.exe" build --quiet --wheel --out-dir $stage $root
if ($LASTEXITCODE) { throw "The wheel was not built." }
Remove-Item "$root\src\omero_annotate_ai\COMMIT"
Remove-Item "$stage\.gitignore" -ErrorAction SilentlyContinue  # uv adds one
Copy-Item "$PSScriptRoot\install.py", "$PSScriptRoot\check.py", "$PSScriptRoot\pyproject.toml", `
    "$PSScriptRoot\uv.lock", "$root\src\omero_annotate_ai\app\assets\icon.ico" $stage

$wheel = Get-Item "$stage\omero_annotate_ai-*.whl"
$version = $wheel.Name.Split("-")[1]
& $Iscc /Qp "/DVersion=$version" "$PSScriptRoot\OMEROAnnotate.iss"
if ($LASTEXITCODE) { throw "Inno Setup failed." }
