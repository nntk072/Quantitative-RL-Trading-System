param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8080
)
$ErrorActionPreference = "Stop"
if (-not $PSBoundParameters.ContainsKey("BindHost") -and $env:QRL_STUDIO_HOST) {
    $BindHost = $env:QRL_STUDIO_HOST
}
if (-not $PSBoundParameters.ContainsKey("Port") -and $env:QRL_STUDIO_PORT) {
    [int]$ConfiguredPort = 0
    if (-not [int]::TryParse($env:QRL_STUDIO_PORT, [ref]$ConfiguredPort) -or $ConfiguredPort -lt 0 -or $ConfiguredPort -gt 65535) {
        throw "QRL_STUDIO_PORT must be an integer between 0 and 65535."
    }
    $Port = $ConfiguredPort
}
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot
$HostArchitecture = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
if ($HostArchitecture -notin @("X64", "Arm64")) {
    throw "Unsupported host architecture: $HostArchitecture"
}
$Candidates = @((Join-Path $RepoRoot ".venv\Scripts\python.exe"), "python")
$PythonExe = $null
foreach ($Candidate in $Candidates) {
    try {
        & $Candidate -c "import platform,struct,sys; allowed={'x64':('amd64','x86_64'),'arm64':('arm64','aarch64')}; sys.exit(0 if struct.calcsize('P') == 8 and platform.machine().lower() in allowed.get(sys.argv[1].lower(), ()) else 1)" $HostArchitecture 2>$null
        if ($LASTEXITCODE -ne 0) { continue }
        & $Candidate -c "import qrl.studio.server" 2>$null
        if ($LASTEXITCODE -eq 0) { $PythonExe = $Candidate; break }
    } catch { continue }
}
if (-not $PythonExe) { throw "No compatible 64-bit Python with Studio dependencies found. Install the project environment." }
Write-Host "Starting QRL Studio on http://${BindHost}:${Port}/"
Write-Host "For authentication, set QRL_STUDIO_API_TOKEN in the environment."
& $PythonExe -m qrl.studio --host $BindHost --port $Port
exit $LASTEXITCODE
