param(
    [string]$ReviewPath = ""
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $repo

$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = (Get-Command python -ErrorAction Stop).Source }
$docforgePython = (Get-Command python -ErrorAction Stop).Source
$docforgeSource = Join-Path $repo 'algorithm\docforge\src'

function Invoke-Python {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Python command failed with exit code $LASTEXITCODE" }
}

function Invoke-Docforge {
    $previousPythonPath = $env:PYTHONPATH
    if ([string]::IsNullOrWhiteSpace($previousPythonPath)) {
        $env:PYTHONPATH = $docforgeSource
    } else {
        $env:PYTHONPATH = "$docforgeSource;$previousPythonPath"
    }
    try {
        & $docforgePython @args
        if ($LASTEXITCODE -ne 0) { throw "docforge command failed with exit code $LASTEXITCODE" }
    } finally {
        $env:PYTHONPATH = $previousPythonPath
    }
}

function Get-FileSha256 {
    param([string]$Path)
    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.IO.File]::ReadAllBytes($Path)
        return ([System.BitConverter]::ToString($sha256.ComputeHash($bytes))).Replace('-', '').ToLowerInvariant()
    } finally {
        $sha256.Dispose()
    }
}

$outputDir = Join-Path $repo 'manuscripts\docx_output'
$manifestDir = Join-Path $outputDir '_manifests'
$docxDir = Join-Path $repo '_tmp\docx'
$current = Join-Path $docxDir 'main-paph2.docx'
New-Item -ItemType Directory -Force -Path $outputDir, $manifestDir, $docxDir | Out-Null

if ([string]::IsNullOrWhiteSpace($ReviewPath)) {
    $review = Get-ChildItem -LiteralPath $outputDir -Filter 'main_*-zwx.docx' -File |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $review) { throw "No main_*-zwx.docx review trace found in $outputDir" }
    $reviewPath = $review.FullName
} else {
    $reviewCandidate = $ReviewPath
    if (-not [IO.Path]::IsPathRooted($reviewCandidate) -and
        -not (Test-Path -LiteralPath $reviewCandidate -PathType Leaf)) {
        $reviewCandidate = Join-Path $outputDir $reviewCandidate
    }
    $reviewPath = (Resolve-Path -LiteralPath $reviewCandidate).Path
}

$mainSources = @(
    'manuscripts/drafts/01.abstract.md',
    'manuscripts/drafts/02.introduction.md',
    'manuscripts/drafts/03.results-and-discussion.md',
    'manuscripts/drafts/04.conclusions.md',
    'manuscripts/drafts/05.captions.md'
)

Write-Host "Review base: $reviewPath" -ForegroundColor Cyan
Write-Host 'Building current main DOCX from Markdown...' -ForegroundColor Cyan
Invoke-Python 'manuscripts/md2docx.py' 'md2docx' @mainSources '-o' $current '--template' 'manuscripts/docx_template/acs_style_template.docx' '--metadata' 'manuscripts/drafts/00.metadata.md' '--bibliography' 'manuscripts/drafts/07.references.json' '--citation-format' 'superscript' '--style' 'template' '--font' 'Times New Roman' '--east-asia-font' 'Times New Roman' '--body-font-size' '9.5' '--abstract-font-size' '9.5' '--caption-font-size' '9.5' '--reference-font-size' '9.5' '--line-numbers' 'on' '--figure-span' 'column' '--heading-before' '6' '--no-title' '--bibliography-scope' 'all' '--force'

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$output = Join-Path $outputDir "main_${stamp}-gmy.docx"
Write-Host 'Applying DOCX diff while preserving zwx comments and revisions...' -ForegroundColor Cyan
Invoke-Docforge '-m' 'docforge' 'redline' $reviewPath $current '-o' $output '--revision-author' 'gmy' '--force'

$hash = Get-FileSha256 $output
$reviewHash = Get-FileSha256 $reviewPath
$currentHash = Get-FileSha256 $current
$trace = [ordered]@{
    schema = 'pap-h2.main-gmy-diff-trace/v1'
    generated_utc = (Get-Date).ToUniversalTime().ToString('o')
    revision_author = 'gmy'
    preserve_base_revisions = $true
    review_base = [ordered]@{ path = $reviewPath; sha256 = $reviewHash }
    current_markdown_build = [ordered]@{ path = $current; sha256 = $currentHash }
    output = [ordered]@{ path = $output; sha256 = $hash }
    command = 'docforge redline <main_*-zwx.docx> _tmp/docx/main-paph2.docx --revision-author gmy (baseline revisions preserved by default)'
}
$tracePath = Join-Path $manifestDir ([IO.Path]::GetFileNameWithoutExtension($output) + '.trace.json')
$traceJson = $trace | ConvertTo-Json -Depth 6
[System.IO.File]::WriteAllText($tracePath, $traceJson, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "gmy DOCX: $output" -ForegroundColor Green
Write-Host "Trace:    $tracePath" -ForegroundColor Green
