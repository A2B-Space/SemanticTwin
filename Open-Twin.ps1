$ErrorActionPreference = "Stop"
$url = "http://127.0.0.1:8881"
function Test-Twin {
    try { return (Invoke-RestMethod "$url/workspace/health" -TimeoutSec 2) -eq "SemanticTwin 3D workspace" }
    catch { return $false }
}
if (!(Test-Twin)) {
    $python = $env:SEMANTICTWIN_WSL_PYTHON
    if (!$python) {
        $linuxHome = wsl.exe -d Ubuntu-24.04 --exec printenv HOME
        if ($LASTEXITCODE -ne 0 -or !$linuxHome) {
            throw "Could not find the Ubuntu-24.04 home directory."
        }
        $python = "$($linuxHome.Trim())/sionna_project/.venv/bin/python"
    }
    $arguments = '-d Ubuntu-24.04 --cd "' + $PSScriptRoot + '" --exec "' + $python + '" workspace_server.py'
    $process = Start-Process wsl.exe -ArgumentList $arguments -WindowStyle Hidden -PassThru
    foreach ($i in 1..40) {
        if (Test-Twin) { break }
        if ($process.HasExited) { break }
        Start-Sleep -Milliseconds 500
    }
    if (!(Test-Twin)) { throw "Could not open the workspace. Check Ubuntu-24.04, the Sionna virtual environment and local port 8881." }
}
Start-Process "$url/twin.html"
