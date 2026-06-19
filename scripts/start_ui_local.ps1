param(
    [int]$Port = 7860,
    [string]$ServerName = "127.0.0.1",
    [string]$CondaEnv = "agent_dev",
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..")
$LogDir = Join-Path $ProjectRoot "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogFile = Join-Path $LogDir "ui_local_$Timestamp.log"
$Url = "http://${ServerName}:$Port"

function Test-PortBusy {
    param([string]$HostName, [int]$PortNumber)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $result = $client.BeginConnect($HostName, $PortNumber, $null, $null)
        $connected = $result.AsyncWaitHandle.WaitOne(250)
        if ($connected) {
            $client.EndConnect($result)
            return $true
        }
        return $false
    }
    catch {
        return $false
    }
    finally {
        $client.Close()
    }
}

Set-Location $ProjectRoot

$env:PYTHONUTF8 = "1"
$env:UI_SERVER_NAME = $ServerName
$env:UI_SERVER_PORT = "$Port"
$env:NO_PROXY = "127.0.0.1,localhost,0.0.0.0,$($env:NO_PROXY)"
$env:no_proxy = $env:NO_PROXY

Write-Host ""
Write-Host "ROCm-FPGA Research Engine local UI" -ForegroundColor Cyan
Write-Host "Project : $ProjectRoot"
Write-Host "Conda   : $CondaEnv"
Write-Host "URL     : $Url"
Write-Host "Log     : $LogFile"
Write-Host ""

if (Test-PortBusy -HostName $ServerName -PortNumber $Port) {
    Write-Host "Port $Port is already in use. Opening the existing UI instead." -ForegroundColor Yellow
    if (-not $NoBrowser) {
        Start-Process $Url
    }
    exit 0
}

if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    throw "conda was not found in PATH. Please open an Anaconda/Miniconda PowerShell Prompt or add conda to PATH."
}

if (-not $NoBrowser) {
    Start-Process powershell -WindowStyle Hidden -ArgumentList @(
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-Command",
        "Start-Sleep -Seconds 4; Start-Process '$Url'"
    )
}

Write-Host "Starting Gradio UI. Keep this window open while recording." -ForegroundColor Green
Write-Host "Press Ctrl+C to stop the UI."
Write-Host ""

conda run -n $CondaEnv python src\ui\app.py 2>&1 | Tee-Object -FilePath $LogFile
