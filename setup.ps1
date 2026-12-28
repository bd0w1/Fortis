# Fortis Desktop setup script (Windows)
# Usage:  right-click -> Run with PowerShell, or:  powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = "Stop"

function Invoke-Native {
    param([scriptblock]$Command)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Command } finally { $ErrorActionPreference = $prev }
}

Write-Host ""
Write-Host "  Fortis - Cybersecurity Advisor : setup" -ForegroundColor Cyan
Write-Host "  ----------------------------------------" -ForegroundColor DarkGray

# 1. Python check
$py = $null
foreach ($c in @("python", "py")) {
    try {
        $v = & $c --version 2>$null
        if ($v -match "Python 3\.(1[0-4]|[0-9])") { $py = $c; break }
    } catch {}
}
if (-not $py) {
    Write-Host ""
    Write-Host "  [X] Python 3.10+ not found." -ForegroundColor Red
    Write-Host "      Install it from https://www.python.org/downloads/" -ForegroundColor Yellow
    Write-Host "      IMPORTANT: tick 'Add python.exe to PATH' in the installer." -ForegroundColor Yellow
    Read-Host "  Press Enter to exit"
    exit 1
}
Write-Host "  [ok] $(& $py --version)"

# 2. venv
Set-Location $PSScriptRoot
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "  [..] Creating virtual environment (one-time)..."
    & $py -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Host "  [X] venv creation failed" -ForegroundColor Red; Read-Host "  Press Enter to exit"; exit 1 }
} else {
    Write-Host "  [ok] Virtual environment exists"
}
$venvPy = ".\.venv\Scripts\python.exe"

# 3. dependencies (skipped when already present)
$probe = Invoke-Native { & $venvPy -c "import fastapi, chromadb, fitz, docx, pptx, openpyxl, reportlab, huggingface_hub, uvicorn, multipart, rank_bm25, matplotlib, webview, pytest" 2>$null }
if ($LASTEXITCODE -ne 0) {
    Write-Host "  [..] Installing dependencies (first run only, ~5 min)..."
    Invoke-Native { & $venvPy -m pip install --disable-pip-version-check -r requirements-dev.txt }
    if ($LASTEXITCODE -ne 0) { Write-Host "  [X] Dependency install failed - check internet connection" -ForegroundColor Red; Read-Host "  Press Enter to exit"; exit 1 }
    Write-Host "  [ok] Dependencies installed"
} else {
    Write-Host "  [ok] Dependencies present"
}

# 4. llama-cpp-python: prebuilt CUDA wheel if GPU, else prebuilt CPU wheel
#    (never builds from source - that needs MSVC/CMake which we can't assume)
$marker = Join-Path $PSScriptRoot ".llama-cuda-ok"
# Use engine.cuda_dll to register CUDA runtime DLLs before importing, so a
# CUDA wheel that needs external DLLs is correctly detected as GPU-capable.
Invoke-Native { & $venvPy -c "from engine.cuda_dll import ensure_cuda_dll_dirs; ensure_cuda_dll_dirs(); import llama_cpp" 2>$null } | Out-Null
$importOk = ($LASTEXITCODE -eq 0)

# A CPU wheel imports fine but has no GPU support. The marker must only exist when the
# installed wheel really supports GPU offload, so verify that before trusting it.
$needInstall = -not $importOk
if ($importOk) {
    Invoke-Native { & $venvPy -c "from engine.cuda_dll import ensure_cuda_dll_dirs; ensure_cuda_dll_dirs(); import llama_cpp; raise SystemExit(0 if llama_cpp.llama_supports_gpu_offload() else 1)" 2>$null } | Out-Null
    if ($LASTEXITCODE -eq 0) {
        if (-not (Test-Path $marker)) { New-Item -ItemType File -Path $marker -Force | Out-Null }
        Write-Host "  [ok] AI engine present (GPU-accelerated)"
    } else {
        # Existing wheel is CPU-only: drop any stale marker and reinstall the CUDA wheel.
        if (Test-Path $marker) { Remove-Item $marker -Force }
        Write-Host "  [..] Existing engine is CPU-only - reinstalling the CUDA wheel..."
        $needInstall = $true
    }
}
if ($needInstall) {
    $hasNvidia = $false
    try {
        $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if ($smi) { & nvidia-smi -L | Out-Null; if ($LASTEXITCODE -eq 0) { $hasNvidia = $true } }
    } catch {}

    Write-Host "  [..] Installing the local AI engine (llama.cpp, ~200 MB)..."
    $ok = $false

    function Test-LlamaImport {
        Invoke-Native { & $venvPy -c "import llama_cpp" 2>$null } | Out-Null
        return ($LASTEXITCODE -eq 0)
    }

    # Runs pip with full output (no --quiet, no stderr suppression) so the user
    # can see exactly why an install fails. Output is sent to the host (visible
    # but NOT in the pipeline) so the function returns only the integer exit code.
    function Invoke-Pip {
        param([string[]]$PipArgs)
        Write-Host "       $(& $venvPy -m pip --version 2>$null)" -ForegroundColor DarkGray
        Write-Host "       pip $($PipArgs -join ' ')" -ForegroundColor DarkGray
        $prev = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try { & $venvPy -m pip @PipArgs 2>&1 | Write-Host } finally { $ErrorActionPreference = $prev }
        $code = $LASTEXITCODE
        Write-Host "       pip exit code: $code" -ForegroundColor DarkGray
        return $code
    }

    if (Test-Path "$venvPy") {
        Invoke-Native { & $venvPy -m pip uninstall --disable-pip-version-check --yes llama_cpp_python 2>$null } | Out-Null
        $LASTEXITCODE = 0
    }

    # Verify the installed wheel is actually a CUDA build. `import llama_cpp` alone is not
    # enough: a CPU wheel imports fine but has no GPU support. llama_supports_gpu_offload()
    # returns True only for CUDA builds. Prints the exception on failure so the user
    # can see exactly why verification failed.
    # CUDA runtime DLLs (cudart, cublas, cudnn) are not on the default Windows
    # DLL search path.  The cu124 wheel's llama.dll needs them to load.
    # engine/cuda_dll.py searches known locations (Ollama's bundled runtime,
    # NVIDIA CUDA toolkit), registers them via os.add_dll_directory, and
    # preloads the critical DLLs via ctypes.WinDLL.  It is a no-op when no
    # CUDA runtime is found.
    #
    # IMPORTANT: Must be a single-line python -c command.  PowerShell 5.1
    # strips double quotes from multi-line strings passed to python -c,
    # causing SyntaxError.  The engine.cuda_dll module handles all logic.
    $CudaDllSetup = 'from engine.cuda_dll import ensure_cuda_dll_dirs; ensure_cuda_dll_dirs()'

    function Test-LlamaCuda {
        # Single-line python -c to avoid PowerShell 5.1 double-quote stripping.
        $script = $CudaDllSetup + '; import llama_cpp; raise SystemExit(0 if llama_cpp.llama_supports_gpu_offload() else 1)'
        $out = Invoke-Native { & $venvPy -c $script 2>&1 }
        $code = $LASTEXITCODE
        if ($code -ne 0) {
            Write-Host "       [X] CUDA verification failed (exit $code):" -ForegroundColor Red
            foreach ($line in $out) { Write-Host "         $line" -ForegroundColor Yellow }
        }
        return ($code -eq 0)
    }

    if ($hasNvidia) {
        Write-Host "       NVIDIA GPU detected - trying the CUDA wheel first..."
        # --index-url (not --extra-index-url) makes the CUDA index the ONLY source, so pip
        # cannot silently fall back to the PyPI CPU wheel when the CUDA index lacks a wheel
        # for this Python version.
        $pipCode = Invoke-Pip @("install", "--disable-pip-version-check", "--only-binary", ":all:", "llama-cpp-python", "--index-url", "https://abetlen.github.io/llama-cpp-python/whl/cu124")
        if ($pipCode -ne 0) {
            Write-Host "       [X] CUDA wheel install failed (pip exit $pipCode) - see output above." -ForegroundColor Red
        }
        # Only verify CUDA if pip actually succeeded; otherwise a stale wheel could
        # pass the import check and mask the failed install.
        if ($pipCode -eq 0 -and (Test-LlamaCuda)) { $ok = $true }
        if ($ok) {
            New-Item -ItemType File -Path $marker -Force | Out-Null
            Write-Host "  [ok] Engine installed (GPU-accelerated)"
        } else {
            Write-Host "       CUDA wheel unavailable or not a CUDA build - cleaning up and trying the CPU wheel..."
            Invoke-Native { & $venvPy -m pip uninstall --disable-pip-version-check --yes llama_cpp_python 2>$null } | Out-Null
            $LASTEXITCODE = 0
        }
    }
    if (-not $ok) {
        Write-Host "       Trying the prebuilt CPU wheel (llama.cpp CPU index)..."
        $pipCode = Invoke-Pip @("install", "--disable-pip-version-check", "--only-binary", ":all:", "llama-cpp-python", "--extra-index-url", "https://abetlen.github.io/llama-cpp-python/whl/cpu")
        if ($pipCode -ne 0) {
            Write-Host "       [X] CPU wheel install failed (pip exit $pipCode) - see output above." -ForegroundColor Red
        }
        if ($pipCode -eq 0 -and (Test-LlamaImport)) { $ok = $true }
        if ($ok) {
            Write-Host "  [ok] Engine installed (CPU)"
        } else {
            Write-Host "       CPU wheel unavailable - cleaning up and trying PyPI (may build from source)..."
            Invoke-Native { & $venvPy -m pip uninstall --disable-pip-version-check --yes llama_cpp_python 2>$null } | Out-Null
            $LASTEXITCODE = 0
        }
    }
    if (-not $ok) {
        $hasMsvc = $false
        try {
            $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
            if (Test-Path $vswhere) {
                $vs = Invoke-Native { & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null }
                if ($vs) { $hasMsvc = $true }
            }
            if (-not $hasMsvc -and (Get-Command cl.exe -ErrorAction SilentlyContinue)) { $hasMsvc = $true }
        } catch {}
        if ($hasMsvc) {
            Write-Host "       No prebuilt wheel - compiling from source with the detected MSVC toolchain (needs CMake+nmake)..."
            $pipCode = Invoke-Pip @("install", "--disable-pip-version-check", "llama-cpp-python")
            if ($pipCode -ne 0) {
                Write-Host "       [X] Source build failed (pip exit $pipCode) - see output above." -ForegroundColor Red
            }
            if ($pipCode -eq 0 -and (Test-LlamaImport)) { $ok = $true }
        }
        if ($ok) {
            Write-Host "  [ok] Engine installed (CPU, built from source)"
        } else {
            Write-Host "  [X] No prebuilt llama-cpp-python wheel for $(& $py --version) on this system." -ForegroundColor Red
            Write-Host "      Options:" -ForegroundColor Yellow
            Write-Host "        1. Install Python 3.13 (has prebuilt wheels) and rerun setup." -ForegroundColor Yellow
            Write-Host "        2. Install Visual Studio Build Tools (Desktop development with C++) and rerun." -ForegroundColor Yellow
            Write-Host "        3. Use the community Windows wheel collection (cp314) from: llama-cpp-wheels on Hugging Face." -ForegroundColor Yellow
            Read-Host "  Press Enter to exit"
            exit 1
        }
    }
}

# 5. offline self-test (fast, no model download)
Write-Host "  [..] Running offline sanity tests..."
$env:EMBEDDING_BACKEND = "hash-stub"
Invoke-Native { & $venvPy -m pytest desktop\tests\ -q --no-header 2>&1 } | Select-Object -Last 15
if ($LASTEXITCODE -ne 0) {
    Write-Host "  [X] Self-test failed - see output above" -ForegroundColor Red
    Read-Host "  Press Enter to exit"
    exit 1
}
Remove-Item Env:EMBEDDING_BACKEND -ErrorAction SilentlyContinue
Write-Host "  [ok] Self-tests passed"

Write-Host ""
Write-Host "  Setup complete. Starting Fortis..." -ForegroundColor Green
Write-Host "  (First chat message downloads the AI model - about 3.4 GB, one time.)"
Write-Host ""
& $venvPy desktop\app.py
