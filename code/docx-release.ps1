param([switch]$Full)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $repo
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = (Get-Command python -ErrorAction Stop).Source }
function Invoke-Python { & $python @args; if ($LASTEXITCODE -ne 0) { throw "Python command failed with exit code $LASTEXITCODE" } }

$pandocDir = Join-Path $repo '_tmp\pandoc-2.9.2.1\pandoc-2.9.2.1'
if (Test-Path -LiteralPath (Join-Path $pandocDir 'pandoc.exe')) {
    $env:PATH = "$pandocDir;$env:PATH"
}
$pandoc = Get-Command pandoc -ErrorAction SilentlyContinue
if (-not $pandoc) { throw 'Pandoc 2.9.2.1 or 3.9.0.1 is required; put pandoc.exe on PATH or in _tmp\pandoc-2.9.2.1\pandoc-2.9.2.1\.' }
$pandocOutput = @(& $pandoc.Source --version)
$pandocExitCode = $LASTEXITCODE
$pandocVersion = $pandocOutput[0]
$pandocVersionMatches = $pandocVersion -match '^pandoc(?:\.exe)?\s+(?:2\.9\.2\.1|3\.9\.0\.1)(?:\s|$)'
if ($pandocExitCode -ne 0 -or -not $pandocVersionMatches) {
    throw "Pandoc 2.9.2.1 or 3.9.0.1 is required; found '$pandocVersion' at $($pandoc.Source). Put a supported pandoc.exe in _tmp\pandoc-2.9.2.1\pandoc-2.9.2.1\ or on PATH."
}
Write-Host "Using $pandocVersion from $($pandoc.Source)" -ForegroundColor Cyan

$docxDir = Join-Path $repo '_tmp\docx'
$outputDir = Join-Path $repo 'manuscripts\docx_output'
$manifestDir = Join-Path $outputDir '_manifests'
$mainDocx = Join-Path $docxDir 'main-paph2.docx'
$siDocx = Join-Path $docxDir 'si-paph2.docx'
$coverDocx = Join-Path $docxDir 'cover-letter-paph2.docx'
$responseDocx = Join-Path $docxDir 'response-letter-paph2.docx'
$responseManifest = Join-Path $docxDir 'response-letter-paph2.manifest.json'
$responseChecksum = Join-Path $docxDir 'response-letter-paph2.sha256'
$mainManifest = Join-Path $docxDir 'main-paph2.manifest.json'
$siManifest = Join-Path $docxDir 'si-paph2.manifest.json'
$mainChecksum = Join-Path $docxDir 'main-paph2.sha256'
$siChecksum = Join-Path $docxDir 'si-paph2.sha256'

# Reuse a build only when its outputs exist, its recorded DOCX is intact, and
# no source, embedded figure, converter, or tool has changed since that build.
function Test-NeedsBuild {
    param([string]$Output, [string]$Manifest, [string]$Checksum, [string[]]$Inputs)
    if ($Full -or -not (Test-Path -LiteralPath $Output -PathType Leaf)) { return $true }
    if ($Manifest) {
        if (-not (Test-Path -LiteralPath $Manifest -PathType Leaf) -or
            -not (Test-Path -LiteralPath $Checksum -PathType Leaf)) { return $true }
        try {
            $record = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
            if (-not $record.output.sha256 -or
                $record.output.sha256 -ne (Get-FileHash -LiteralPath $Output -Algorithm SHA256).Hash) { return $true }
            $Inputs += @($record.figures | ForEach-Object { $_.path })
        } catch { return $true }
    }
    $builtAt = (Get-Item -LiteralPath $Output).LastWriteTimeUtc
    foreach ($source in $Inputs) {
        if (-not (Test-Path -LiteralPath $source -PathType Leaf) -or
            (Get-Item -LiteralPath $source).LastWriteTimeUtc -gt $builtAt) { return $true }
    }
    return $false
}

$converterSources = @((Join-Path $repo 'manuscripts\md2docx.py'), (Join-Path $repo 'manuscripts\promote_heading.py'), (Join-Path $repo 'manuscripts\jpcl_postprocess.py'), $MyInvocation.MyCommand.Path, $pandoc.Source) +
    @(Get-ChildItem -LiteralPath (Join-Path $repo 'algorithm\docforge\src') -Filter '*.py' -Recurse -File | ForEach-Object { $_.FullName })
$sharedInputs = @('manuscripts/drafts/00.metadata.md', 'manuscripts/drafts/07.references.json') |
    ForEach-Object { Join-Path $repo $_ }
$mainInputs = @('manuscripts/drafts/01.abstract.md', 'manuscripts/drafts/02.introduction.md',
    'manuscripts/drafts/03.results-and-discussion.md', 'manuscripts/drafts/04.conclusions.md',
    'manuscripts/drafts/05.captions.md', 'manuscripts/docx_template/acs_style_template.docx',
    'manuscripts/drafts/08.toc.md', 'figures/toc/toc.png') |
    ForEach-Object { Join-Path $repo $_ }
$siInputs = @('manuscripts/drafts/06.supporting-information.md',
    'manuscripts/docx_template/si-template.docx') | ForEach-Object { Join-Path $repo $_ }

Write-Host '== QA ==' -ForegroundColor Cyan
& $python 'scripts/qa/run_qa.py' '--with-figures'
if ($LASTEXITCODE -ne 0) { throw "Manuscript and figure QA failed with exit code $LASTEXITCODE" }

Write-Host '== Prepare DOCX outputs ==' -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $docxDir, $outputDir, $manifestDir | Out-Null

if (Test-NeedsBuild $mainDocx $mainManifest $mainChecksum ($mainInputs + $sharedInputs + $converterSources)) {
    Write-Host '== Build main manuscript ==' -ForegroundColor Cyan
    & $python 'manuscripts/md2docx.py' 'md2docx' 'manuscripts/drafts/01.abstract.md' 'manuscripts/drafts/08.toc.md' 'manuscripts/drafts/02.introduction.md' 'manuscripts/drafts/03.results-and-discussion.md' 'manuscripts/drafts/04.conclusions.md' 'manuscripts/drafts/05.captions.md' '-o' $mainDocx '--template' 'manuscripts/docx_template/acs_style_template.docx' '--metadata' 'manuscripts/drafts/00.metadata.md' '--bibliography' 'manuscripts/drafts/07.references.json' '--citation-format' 'superscript' '--style' 'template' '--font' 'Times New Roman' '--east-asia-font' 'Times New Roman' '--body-font-size' '9.5' '--abstract-font-size' '9.5' '--caption-font-size' '9.5' '--reference-font-size' '9.5' '--line-numbers' 'on' '--figure-span' 'column' '--heading-before' '6' '--no-title' '--bibliography-scope' 'all' '--force'
    if ($LASTEXITCODE -ne 0) { throw "Main DOCX build failed with exit code $LASTEXITCODE" }
    & $python 'manuscripts/jpcl_postprocess.py' $mainDocx '--kind' 'main'
    if ($LASTEXITCODE -ne 0) { throw "Main JPCL post-processing failed with exit code $LASTEXITCODE" }
} else { Write-Host 'Main manuscript unchanged; reusing DOCX.' }

if (Test-NeedsBuild $siDocx $siManifest $siChecksum ($siInputs + $sharedInputs + @($mainManifest) + $converterSources)) {
    Write-Host '== Build supporting information ==' -ForegroundColor Cyan
    & $python 'manuscripts/md2docx.py' 'md2docx' 'manuscripts/drafts/06.supporting-information.md' '-o' $siDocx '--template' 'manuscripts/docx_template/si-template.docx' '--metadata' 'manuscripts/drafts/00.metadata.md' '--bibliography' 'manuscripts/drafts/07.references.json' '--citation-base' $mainManifest '--citation-format' 'superscript' '--numbering-prefix' 'S' '--restart-heading-numbering' '--body-first-line-chars' '2' '--page-break-before-h1' '--omit-metadata-back-matter' '--style' 'template' '--font' 'Times New Roman' '--east-asia-font' 'Times New Roman' '--line-numbers' 'template' '--figure-span' 'column' '--heading-before' '6' '--force'
    if ($LASTEXITCODE -ne 0) { throw "SI DOCX build failed with exit code $LASTEXITCODE" }
    & $python 'manuscripts/jpcl_postprocess.py' $siDocx '--kind' 'si'
    if ($LASTEXITCODE -ne 0) { throw "SI JPCL post-processing failed with exit code $LASTEXITCODE" }
} else { Write-Host 'Supporting information unchanged; reusing DOCX.' }

if (Test-NeedsBuild $coverDocx '' '' (@((Join-Path $repo 'manuscripts/drafts/cover-letter.md')) + $converterSources)) {
    Write-Host '== Build cover letter ==' -ForegroundColor Cyan
    & $python 'manuscripts/md2docx.py' 'md2docx' 'manuscripts/drafts/cover-letter.md' '-o' $coverDocx '--force'
    if ($LASTEXITCODE -ne 0) { throw "Cover letter build failed with exit code $LASTEXITCODE" }
    & $python 'manuscripts/jpcl_postprocess.py' $coverDocx '--kind' 'cover'
    if ($LASTEXITCODE -ne 0) { throw "Cover letter JPCL post-processing failed with exit code $LASTEXITCODE" }
} else { Write-Host 'Cover letter unchanged; reusing DOCX.' }

$responseInputs = @('manuscripts/drafts/response-letter-r1.md',
    'manuscripts/drafts/00.metadata-response-letter.md', 'manuscripts/docx_template/response-letter-template.docx') |
    ForEach-Object { Join-Path $repo $_ }
if (Test-NeedsBuild $responseDocx $responseManifest $responseChecksum ($responseInputs + $converterSources)) {
    Write-Host '== Build response letter ==' -ForegroundColor Cyan
    & $python 'manuscripts/md2docx.py' 'md2docx' 'manuscripts/drafts/response-letter-r1.md' '-o' $responseDocx '--template' 'manuscripts/docx_template/response-letter-template.docx' '--metadata' 'manuscripts/drafts/00.metadata-response-letter.md' '--title' 'Response Letter for Chemistry before Collapse in Perovskite-Type Energetic Materials' '--no-title' '--style' 'template' '--font' 'Times New Roman' '--east-asia-font' 'Times New Roman' '--force'
    if ($LASTEXITCODE -ne 0) { throw "Response DOCX build failed with exit code $LASTEXITCODE" }
    & $python 'manuscripts/jpcl_postprocess.py' $responseDocx '--kind' 'response' '--draft' 'manuscripts/drafts/response-letter-r1.md'
    if ($LASTEXITCODE -ne 0) { throw "Response title post-processing failed with exit code $LASTEXITCODE" }
} else { Write-Host 'Response letter unchanged; reusing DOCX.' }

Write-Host '== Verify and publish release ==' -ForegroundColor Cyan
& $python 'manuscripts/md2docx.py' 'check' $mainDocx '--verify-clean' '--verify-template'
if ($LASTEXITCODE -ne 0) { throw "Main DOCX verification failed with exit code $LASTEXITCODE" }
& $python 'manuscripts/md2docx.py' 'check' $siDocx '--verify-clean' '--verify-template'
if ($LASTEXITCODE -ne 0) { throw "SI DOCX verification failed with exit code $LASTEXITCODE" }
& $python 'manuscripts/md2docx.py' 'check' $responseDocx '--verify-clean' '--verify-template'
if ($LASTEXITCODE -ne 0) { throw "Response DOCX verification failed with exit code $LASTEXITCODE" }
& $python 'scripts/qa/docx_table_cells.py' 'manuscripts/drafts/06.supporting-information.md' $siDocx
if ($LASTEXITCODE -ne 0) { throw "SI table cell check failed with exit code $LASTEXITCODE" }
& $python 'scripts/qa/docx_inline_math_gate.py' $siDocx
if ($LASTEXITCODE -ne 0) { throw "SI inline math check failed with exit code $LASTEXITCODE" }
& $python 'scripts/qa/docx_figure_freshness.py' $mainManifest $siManifest
if ($LASTEXITCODE -ne 0) { throw "Figure freshness check failed with exit code $LASTEXITCODE" }

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
foreach ($item in @(
    @{ Source = $mainDocx; Name = "paph2-main_$stamp.docx"; Dir = $outputDir },
    @{ Source = $mainManifest; Name = "paph2-main_$stamp.manifest.json"; Dir = $manifestDir },
    @{ Source = $siDocx; Name = "paph2-si_$stamp.docx"; Dir = $outputDir },
    @{ Source = $siManifest; Name = "paph2-si_$stamp.manifest.json"; Dir = $manifestDir },
    @{ Source = $coverDocx; Name = "paph2-cover-letter_$stamp.docx"; Dir = $outputDir },
    @{ Source = $responseDocx; Name = "paph2-response-letter_$stamp.docx"; Dir = $outputDir },
    @{ Source = $responseManifest; Name = "paph2-response-letter_$stamp.manifest.json"; Dir = $manifestDir }
)) { Copy-Item -LiteralPath $item.Source -Destination (Join-Path $item.Dir $item.Name) -Force }

# Build the single comparison against the verified JPCL main file.
& $python 'scripts/qa/jpcl_revision_baseline_gate.py' '--manifest' 'docs/data/jpcl-revision-baseline.json'
if ($LASTEXITCODE -ne 0) { throw 'JPCL baseline verification failed' }
$jpclMain = Join-Path $outputDir 'manuscript-jpcl.docx'
$trackedOut = Join-Path $outputDir "paph2-main_${stamp}_tracked-vs-jpcl.docx"
& $python 'manuscripts/md2docx.py' 'redline' $jpclMain $mainDocx '-o' $trackedOut '--revision-author' 'gmy' '--force'
if ($LASTEXITCODE -ne 0) { throw 'Main tracked-vs-JPCL comparison failed' }

foreach ($name in @(
    "paph2-main_$stamp.docx", "paph2-si_$stamp.docx", "paph2-cover-letter_$stamp.docx", "paph2-response-letter_$stamp.docx",
    "paph2-main_${stamp}_tracked-vs-jpcl.docx"
)) {
    $path = Join-Path $outputDir $name
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant()
    "$hash  $name" | Set-Content -LiteralPath (Join-Path $manifestDir ($name -replace '\.docx$', '.sha256')) -Encoding ascii
}
Write-Host "DOCX release: $stamp (clean + tracked-vs-jpcl)" -ForegroundColor Green
