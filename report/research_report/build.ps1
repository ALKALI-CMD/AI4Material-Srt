$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$buildDir = [IO.Path]::GetFullPath((Join-Path $projectRoot 'report/output/build/research_report'))
$reportDir = [IO.Path]::GetFullPath((Join-Path $projectRoot 'report/research_report'))
foreach ($target in @($buildDir, $reportDir)) {
    if (-not $target.StartsWith($projectRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Output path is outside project: $target"
    }
    New-Item -ItemType Directory -Force -Path $target | Out-Null
}
Push-Location -LiteralPath $PSScriptRoot
try {
    for ($pass = 1; $pass -le 2; $pass++) {
        & xelatex -no-pdf -interaction=nonstopmode -halt-on-error -file-line-error "-output-directory=$buildDir" -jobname=research_report main.tex
        if ($LASTEXITCODE -ne 0) { throw "XeLaTeX pass $pass failed; inspect report/output/build/research_report/research_report.log." }
    }
    $stagedPdf = Join-Path $buildDir 'research_report.new.pdf'
    & xdvipdfmx -q -o $stagedPdf (Join-Path $buildDir 'research_report.xdv')
    if ($LASTEXITCODE -ne 0) { throw 'PDF conversion failed.' }
    Move-Item -LiteralPath $stagedPdf -Destination (Join-Path $reportDir 'main.pdf') -Force
    Write-Output 'Built report/research_report/main.pdf'
}
finally {
    Pop-Location
}
