$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)

$LogFile = "experiments\asama2\overnight_run.log"
New-Item -ItemType Directory -Force -Path "experiments\asama2" | Out-Null

function Write-Log($msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] $msg"
    $line | Tee-Object -FilePath $LogFile -Append
}

function Invoke-Step($label, $cmdArgs) {
    Write-Log "START: $label"
    & .\venv\Scripts\python.exe -u @cmdArgs 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $LogFile -Append
    if ($LASTEXITCODE -ne 0) {
        Write-Log "ERROR: $label exited with code $LASTEXITCODE"
        exit $LASTEXITCODE
    }
    Write-Log "DONE: $label"
}

Write-Log "=== ASAMA 2 PIPELINE RESUMED ==="

# Phase 0: Finish remaining MediaPipe-only extraction (resumes from 1615/1632) + audit + 24 gym videos
Invoke-Step "Phase 0A: Finish MediaPipe-only Kaggle cache" @(
    "toplu_egitim_hazirla.py",
    "--dataset-dir", "C:\Users\Emre Durak\Desktop\spordataset",
    "--cache-dir", "dataset_cache_v6_mp_only",
    "--engine", "MEDIAPIPE",
    "--pose-stride", "2",
    "--workers", "4"
)

Invoke-Step "Phase 0B: MediaPipe-only quality audit" @(
    "veri_seti_ayikla.py",
    "--cache-dir", "dataset_cache_v6_mp_only",
    "--dataset-root", "C:\Users\Emre Durak\Desktop\spordataset"
)

$mpGymCount = (Get-ChildItem "dataset_cache_v6_mp_only\user_gym_raw\*.npz" -ErrorAction SilentlyContinue).Count
if ($mpGymCount -lt 24) {
    Invoke-Step "Phase 0C: MediaPipe-only 24 gym videos extraction" @(
        "scripts\asama1_extract_gym_raw_cache.py",
        "--engine", "MEDIAPIPE",
        "--raw-cache-dir", "dataset_cache_v6_mp_only\user_gym_raw",
        "--out-diff-csv", "experiments\asama2\mp_only_feature_diff.csv"
    )
} else {
    Write-Log "SKIP: Phase 0C (24 MP gym raw npz already present)"
}

# Phase 1: Fast CPU Tabular Baselines (RF & LightGBM x 2 CV x 5 seeds = 20 runs)
Invoke-Step "Phase 1: CPU Tabular Baselines (RF & LightGBM x 5 seeds x 2 CV)" @(
    "scripts\asama2_run_benchmarks.py",
    "--phase", "cv",
    "--models", "rf_win_stats,lgbm_win_stats",
    "--cv-modes", "clip_stratified,source_grouped",
    "--seeds", "42,102,202,302,402"
)

# Phase 2: GPU Neural Models (4 models x 2 CV x 5 seeds = 40 runs; resumes past completed JSONs)
Invoke-Step "Phase 2: GPU Neural Benchmarks (5 seeds x 2 CV x 4 models)" @(
    "scripts\asama2_run_benchmarks.py",
    "--phase", "cv",
    "--models", "simple_1d_cnn,bilstm,stgcn_biomech,tcn_bigru_attn",
    "--cv-modes", "clip_stratified,source_grouped",
    "--seeds", "42,102,202,302,402",
    "--epochs-neural", "75"
)

# Phase 3: Ablation Studies (4 ablations x 3 seeds on source_grouped CV)
Invoke-Step "Phase 3: Ablations (quality, yolo_fusion, augmentation, gym_train)" @(
    "scripts\asama2_run_benchmarks.py",
    "--phase", "ablation",
    "--epochs-neural", "75"
)

# Phase 4: Final CSV Export, 600 DPI PNG+PDF Charts, and Report
Invoke-Step "Phase 4A: Export all CSVs" @("scripts\asama2_run_benchmarks.py", "--phase", "export")
Invoke-Step "Phase 4B: Generate 600 DPI PNG + PDF charts" @("scripts\asama2_plot_results.py")
Invoke-Step "Phase 4C: Generate asama2_rapor.md" @("scripts\asama2_write_report.py")

Write-Log "=== ASAMA 2 OVERNIGHT PIPELINE COMPLETED SUCCESSFULLY ==="
