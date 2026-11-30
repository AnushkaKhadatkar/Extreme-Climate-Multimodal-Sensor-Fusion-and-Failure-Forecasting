<#
For a teammate on Windows: install what the download needs (a Python environment with duckdb, and Microsoft's azcopy),
then run pipeline/download.py. Run from the repository root:

  powershell -ExecutionPolicy Bypass -File pipeline\get_data.ps1                      # data, environment, checkpoint
  powershell -ExecutionPolicy Bypass -File pipeline\get_data.ps1 -Get all
  powershell -ExecutionPolicy Bypass -File pipeline\get_data.ps1 -Get processed,results

Needs Python 3.10+ and, for the Docker images, Docker Desktop. Put the access settings in ..\.env first (pipeline/README.md).
#>
param([string[]]$Get = @("train"), [switch]$NoDockerLoad)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..").Path
$base = Split-Path $repo -Parent

if (-not (Test-Path "$base\.env")) {
    throw "Missing $base\.env. Create it with AZURE_STORAGE_ACCOUNT and AZURE_STORAGE_CONTAINER (see pipeline\README.md)."
}

$venvPy = "$base\.venv-pipeline\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    $py = (Get-Command python -ErrorAction SilentlyContinue).Source
    if (-not $py) { throw "Python 3.10+ is needed: install it, then run this again." }
    & $py -m venv "$base\.venv-pipeline"
    if ($LASTEXITCODE -ne 0) { throw "could not create the Python environment" }
}
& $venvPy -m pip install --disable-pip-version-check -q duckdb
if ($LASTEXITCODE -ne 0) { throw "could not install duckdb" }

$azcopy = "$base\.tools\azcopy\azcopy.exe"
if (-not (Test-Path $azcopy) -and -not (Get-Command azcopy -ErrorAction SilentlyContinue)) {
    Write-Host "Downloading azcopy from Microsoft..."
    $dl = "$base\.tools\azcopy_download"
    New-Item -ItemType Directory -Force $dl | Out-Null
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest -Uri "https://aka.ms/downloadazcopy-v10-windows" -OutFile "$dl\azcopy.zip" -UseBasicParsing
    Expand-Archive "$dl\azcopy.zip" -DestinationPath "$dl\unzipped" -Force
    $exe = Get-ChildItem "$dl\unzipped" -Recurse -Filter azcopy.exe | Select-Object -First 1
    $sig = Get-AuthenticodeSignature $exe.FullName
    if ($sig.Status -ne "Valid" -or $sig.SignerCertificate.Subject -notmatch "O=Microsoft Corporation") {
        throw "azcopy signature check failed; not installing it"
    }
    New-Item -ItemType Directory -Force "$base\.tools\azcopy" | Out-Null
    Copy-Item $exe.FullName $azcopy
}

$groups = @($Get | ForEach-Object { $_ -split "," } | Where-Object { $_ })
$argsList = @("$repo\pipeline\download.py", "--get") + $groups
if (-not $NoDockerLoad) { $argsList += "--load-docker" }
& $venvPy @argsList
exit $LASTEXITCODE
