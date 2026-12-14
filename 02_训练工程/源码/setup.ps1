param(
    [string]$Python = "",
    [switch]$CpuOnly,
    [switch]$SkipWeights,
    [switch]$Cu128
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
function Run-Native([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $Arguments" }
}
if (-not $Python) {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) {
        $found = & $launcher.Source -3.11 -c 'import sys; print(sys.executable)' 2>$null
        if ($LASTEXITCODE -eq 0) { $Python = $found.Trim() }
    }
    if (-not $Python) {
        $candidate = Get-Command python -ErrorAction SilentlyContinue
        if ($candidate) {
            $found = & $candidate.Source -c 'import sys; print(sys.executable) if (3,10)<=sys.version_info[:2]<=(3,12) else sys.exit(1)' 2>$null
            if ($LASTEXITCODE -eq 0) { $Python = $found.Trim() }
        }
    }
    if (-not $Python) {
        # Official signed installer, local runtime, no PATH or file association changes.
        $runtime = Join-Path $PSScriptRoot '.runtime\python311'
        $Python = Join-Path $runtime 'python.exe'
        if (-not (Test-Path -LiteralPath $Python)) {
            New-Item -ItemType Directory -Force -Path '.runtime' | Out-Null
            $installer = Join-Path $PSScriptRoot '.runtime\python-3.11.9-amd64.exe'
            Invoke-WebRequest -UseBasicParsing -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe' -OutFile $installer
            $signature = Get-AuthenticodeSignature -LiteralPath $installer
            if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'Python Software Foundation') {
                throw 'Python installer signature verification failed.'
            }
            $process = Start-Process -FilePath $installer -ArgumentList @('/quiet','InstallAllUsers=0', ('TargetDir="' + $runtime + '"'), 'Include_launcher=0','PrependPath=0','Shortcuts=0','AssociateFiles=0','Include_test=0') -WindowStyle Hidden -Wait -PassThru
            if ($process.ExitCode -notin @(0,3010)) { throw "Python installer failed: $($process.ExitCode)" }
        }
    }
}
Run-Native $Python @('-c','import sys,struct; assert (3,10)<=sys.version_info[:2]<=(3,12) and struct.calcsize(''P'')==8, ''Requires 64-bit Python 3.10-3.12''')
$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) { Run-Native $Python @('-m','venv','.venv') }
Run-Native $venvPython @('-m','pip','install','pip==25.0.1')
if (-not $CpuOnly) {
    $gpuName = (nvidia-smi --query-gpu=name --format=csv,noheader 2>$null | Select-Object -First 1)
    if ($gpuName -match '5090') { $Cu128 = $true }
}
New-Item -ItemType Directory -Force -Path 'work' | Out-Null
if ($Cu128) {
    [IO.File]::WriteAllText((Join-Path $PSScriptRoot 'work\hardware_baseline.txt'), 'rtx5090', [Text.UTF8Encoding]::new($false))
} elseif (-not $CpuOnly) {
    [IO.File]::WriteAllText((Join-Path $PSScriptRoot 'work\hardware_baseline.txt'), 'rtx2060', [Text.UTF8Encoding]::new($false))
}
if ($CpuOnly) {
    Run-Native $venvPython @('-m','pip','install','torch==2.5.1','torchvision==0.20.1','--index-url','https://download.pytorch.org/whl/cpu')
    # Override only the CUDA build suffix; all other package pins stay the same.
    $content = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'requirements.txt')).Replace('+cu121','')
    $cpuRequirements = Join-Path $PSScriptRoot '.venv\requirements-cpu.txt'
    [IO.File]::WriteAllText($cpuRequirements, $content, [Text.UTF8Encoding]::new($false))
    Run-Native $venvPython @('-m','pip','install','-r',$cpuRequirements)
} elseif ($Cu128) {
    Run-Native $venvPython @('-m','pip','install','torch==2.7.1+cu128','torchvision==0.22.1+cu128','--index-url','https://download.pytorch.org/whl/cu128')
    Run-Native $venvPython @('-m','pip','install','-r','requirements-rtx5090.txt')
} else {
    Run-Native $venvPython @('-m','pip','install','torch==2.5.1+cu121','torchvision==0.20.1+cu121','--index-url','https://download.pytorch.org/whl/cu121')
    Run-Native $venvPython @('-m','pip','install','-r','requirements.txt')
}
Run-Native $venvPython @('-m','pip','check')
if (-not $SkipWeights) { Run-Native $venvPython @('tools.py','fetch-weights') }
if ($CpuOnly) { Run-Native $venvPython @('tools.py','doctor') }
else { Run-Native $venvPython @('tools.py','doctor','--require-cuda','--check-pins') }
Write-Host 'Environment ready. Run .\.venv\Scripts\python.exe tools.py smoke to verify training.'
