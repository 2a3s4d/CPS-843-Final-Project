$ErrorActionPreference = "Stop"

$videosDirectory = Join-Path $PSScriptRoot "Videos"
$mainScript = Join-Path $PSScriptRoot "main.py"
$trackers = @("csrt", "klt")
$failedRuns = @()
$eligibleVideoCount = 0

if (-not (Test-Path -LiteralPath $videosDirectory -PathType Container)) {
    throw "Videos directory not found: $videosDirectory"
}

$videos = Get-ChildItem -LiteralPath $videosDirectory -File |
    Where-Object { $_.Extension -match '^\.(mp4|mov|avi)$' } |
    Sort-Object Name

foreach ($video in $videos) {
    $massMatch = [regex]::Match($video.BaseName, '\d+(?:\.\d+)?')
    if (-not $massMatch.Success) {
        Write-Warning "Skipping '$($video.Name)': no numeric mass found in its filename."
        continue
    }

    $eligibleVideoCount++
    $mass = $massMatch.Value
    foreach ($tracker in $trackers) {
        Write-Host "`nRunning $($video.Name) with $tracker (mass $mass kg)"
        & py $mainScript $video.FullName --mass $mass --tracker $tracker
        if ($LASTEXITCODE -ne 0) {
            $failedRuns += "$($video.Name) ($tracker), exit code $LASTEXITCODE"
            Write-Warning "Run failed; continuing with the next tracker/video."
        }
    }
}

if ($eligibleVideoCount -eq 0) {
    throw "No supported video files with a numeric mass were found in '$videosDirectory'."
}

if ($failedRuns.Count -gt 0) {
    Write-Error "Some runs failed:`n$($failedRuns -join "`n")"
    exit 1
}

Write-Host "`nAll video/tracker runs completed successfully."
