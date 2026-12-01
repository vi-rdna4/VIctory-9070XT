<#
.SYNOPSIS
    Starts the title with the settings this fork is played and measured with:
    Series X profile (3840x2160 output), ray tracing on, borderless fullscreen.
.DESCRIPTION
    Every setting below was kept only after repeated measurements (README.md, "Settings we use").
    Your own dump and every derived file (shader cache, pipelines, saves) stay OUTSIDE this
    repository: the tools refuse to write game-derived data below it.

    Before the first run, and after each new build or driver, the script translates the shaders
    and makes the pipelines earlier runs used (minutes the first time; both resume where stopped).
.PARAMETER GameDir
    Folder of your own dump, the one holding game_scarlett_master.exe and shaders.rpf.
.PARAMETER CacheDir
    Shader and pipeline cache. Default: %LOCALAPPDATA%\VIctory\cache-series-x
.PARAMETER DataDir
    What the title saves. Default: %LOCALAPPDATA%\VIctory\data
.PARAMETER NoRayTracing
    The title's ray-traced lighting off (an estimated ambient light instead): faster, less pretty.
.PARAMETER Windowed
    Stay in a window (F11 toggles anyway). AMD Fluid Motion Frames needs fullscreen.
.PARAMETER NoPanel
    No on-screen figures (F3 toggles anyway).
.PARAMETER SkipPrep
    Do not check the shader cache and the pipelines before starting.
.EXAMPLE
    scripts\play-series-x.ps1 -GameDir 'D:\MyDump'
#>
param(
    [Parameter(Mandatory)][string]$GameDir,
    [string]$CacheDir = (Join-Path $env:LOCALAPPDATA 'VIctory\cache-series-x'),
    [string]$DataDir = (Join-Path $env:LOCALAPPDATA 'VIctory\data'),
    [switch]$NoRayTracing,
    [switch]$Windowed,
    [switch]$NoPanel,
    [switch]$SkipPrep
)
$ErrorActionPreference = 'Stop'

$Repo = Resolve-Path (Join-Path $PSScriptRoot '..')
$Victory = Join-Path $Repo 'target\release\victory.exe'
if (-not (Test-Path $Victory)) { Write-Error "No $Victory. Build it first (README.md, 'Build')."; exit 1 }
$GameExe = Join-Path $GameDir 'game_scarlett_master.exe'
$ShadersRpf = Join-Path $GameDir 'shaders.rpf'
if (-not (Test-Path $GameExe)) { Write-Error "No $GameExe. Point -GameDir at your own dump."; exit 1 }

# Settings left over in this window go; only the paths are set again below.
Get-ChildItem Env:VICTORY_* | ForEach-Object { Remove-Item "Env:$($_.Name)" }
$env:VICTORY_GAME_DIR = $GameDir
$env:VICTORY_CACHE_DIR = $CacheDir
$env:VICTORY_DATA_DIR = $DataDir
if (-not $env:RUST_LOG) { $env:VICTORY_LOG = 'warn' }

# --- The profile (one table, the same for every run) ---------------------------------------
$Settings = [ordered]@{
    # Submission thread and copies of title memory
    VICTORY_THIN = '1'; VICTORY_THIN_THREADS = '4'; VICTORY_JOIN_PARTS = '8'
    VICTORY_JOIN_COPIES = '1'; VICTORY_MAP_THREADS = '1'; VICTORY_SUBMIT_FRAMES = '0'
    VICTORY_COPY_BESIDE = '1'; VICTORY_STORE_BESIDE = '1'; VICTORY_COPY_SPLIT_KB = '0'
    VICTORY_WC_NO_BACK = '1'; VICTORY_LIST_FRONTS = '1'
    # Steps done on the card instead of waiting for it
    VICTORY_CARD_STEPS = '2'; VICTORY_CARD_AWAKE = '1'; VICTORY_CARD_REHASH_RUNS = '1'
    VICTORY_CARD_BUFFERS_MIN_KB = '64'
    VICTORY_FILL_TITLE = '1'; VICTORY_PLACED_ORDER = '1'
    VICTORY_PLACED_FILL_CARD = '1'; VICTORY_PLACED_STALE_FIX = '1'
    VICTORY_INDIRECT_WINDOW = '1'; VICTORY_INDIRECT_BATCH = '2'
    # What the card wrote, back to title memory
    VICTORY_RELAY = '2'; VICTORY_RELAY_COPY = '1'; VICTORY_WIDE_BACK = '1'
    # Textures
    VICTORY_UPLOAD_AHEAD = '1'; VICTORY_TEXTURE_NO_WAIT = '1'; VICTORY_LEVELS_ON_DEMAND = '0'
    VICTORY_TEXTURE_ROOM_PERCENT = '94'; VICTORY_TEXTURE_STAGE_MB = '256'
    # Picture fixes
    VICTORY_SIZES_AT_PRESENT = '1'; VICTORY_HEAP_SYNC_STAMP = '1'; VICTORY_NEUTRAL_ALPHA = '0'
    VICTORY_EARLY_DEPTH = '1'; VICTORY_SHOW_AFTER = '1'
    VICTORY_AMBIENT = '0.8'; VICTORY_AMBIENT_AIR = '1.5'
    # Pipelines: write down the ones used, so that the next prep makes them ahead
    VICTORY_PIPELINE_BOOK = '1'
}
if (-not $NoRayTracing) {
    $Settings.VICTORY_BVH_BUILDER = '1'     # the title's ray-traced lighting
    $Settings.VICTORY_BVH_SIZE_COPY = '1'   # compacted sizes copied after the card's work: no black patches
}
if (-not $Windowed) { $Settings.VICTORY_FULLSCREEN = '1' }   # borderless fullscreen (needed by AFMF), F11
if (-not $NoPanel) { $Settings.VICTORY_PANEL = '1' }         # native frames per second etc., F3

# VICTORY_EARLY_DEPTH changes the translated shaders: it must be set while the cache is prepared,
# or what the title asks for is not in the cache and gets translated again while playing.
$env:VICTORY_EARLY_DEPTH = $Settings.VICTORY_EARLY_DEPTH

Push-Location $Repo
try {
    if (-not $SkipPrep) {
        if (Test-Path $ShadersRpf) {
            Write-Host '[prep] Shader cache (minutes the first time)...'
            & $Victory shaders $ShadersRpf
        }
        $Marker = Join-Path $CacheDir 'pipelines\warm-done.txt'
        $Known = Join-Path $CacheDir 'pipelines\known-pipelines.bin'
        $NewOnes = (Test-Path $Marker) -and (Test-Path $Known) -and
            ((Get-Item $Known).LastWriteTime -gt (Get-Item $Marker).LastWriteTime)
        if ((Test-Path $Known) -and (-not (Test-Path $Marker) -or $NewOnes)) {
            Write-Host '[prep] Pipelines used by earlier runs...'
            & $Victory warm --used
        }
    }
    foreach ($k in $Settings.Keys) { Set-Item "Env:$k" $Settings[$k] }
    Write-Host '[run] Series X profile' $(if ($NoRayTracing) { 'without ray tracing' } else { 'with ray tracing' })
    & $Victory run $GameExe --console series-x --execute
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
