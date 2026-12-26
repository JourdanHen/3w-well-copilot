<#
.SYNOPSIS
    Baixa e organiza localmente o Petrobras 3W Dataset v2.0.0, o 3W Toolkit e os 24 PDFs acadêmicos oficiais.
.DESCRIPTION
    Script idempotente para configurar uma nova máquina após clonar o repositório do GitHub.
    Mantém os arquivos pesados (~2 GB) fora do histórico Git do projeto, garantindo reprodutibilidade em 1 comando.
#>
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ExternalRepo = Join-Path $ProjectRoot "external\petrobras-3w"
$RawDataDir = Join-Path $ProjectRoot "data\raw\3w_v2"
$OfficialDocsDir = Join-Path $ProjectRoot "docs\references\3w_official"
$PdfsDir = Join-Path $ProjectRoot "docs\references\academic_pdfs\theses_and_tccs"

Write-Host "==> [1/4] Verificando repositório oficial Petrobras 3W..." -ForegroundColor Cyan
if (-not (Test-Path (Join-Path $ExternalRepo ".git"))) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $ExternalRepo) | Out-Null
    git clone --depth 1 https://github.com/petrobras/3W.git $ExternalRepo
} else {
    Write-Host "    Clone oficial já presente em external/petrobras-3w." -ForegroundColor Gray
}

Write-Host "==> [2/4] Organizando 3W Dataset v2.0.0 (.parquet) em data/raw/3w_v2..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $RawDataDir | Out-Null
$SourceDataset = Join-Path $ExternalRepo "dataset"
if ((Test-Path $SourceDataset) -and ((Get-ChildItem $SourceDataset -Force | Measure-Object).Count -gt 0)) {
    Move-Item -Path (Join-Path $SourceDataset "*") -Destination $RawDataDir -Force
}

Write-Host "==> [3/4] Copiando documentação técnica oficial..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $OfficialDocsDir | Out-Null
foreach ($doc in @("3W_DATASET_STRUCTURE.md", "3W_TOOLKIT_STRUCTURE.md", "LISTS_OF_CITATIONS.md", "CITATION.md")) {
    $src = Join-Path $ExternalRepo $doc
    if (Test-Path $src) { Copy-Item $src $OfficialDocsDir -Force }
}
$iniPath = Join-Path $RawDataDir "dataset.ini"
if (Test-Path $iniPath) { Copy-Item $iniPath $OfficialDocsDir -Force }

Write-Host "==> [4/4] Copiando 24 teses, dissertações e TCCs oficiais para estudo..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $PdfsDir | Out-Null
$SourcePdfs = Join-Path $ExternalRepo "pdfs"
if (Test-Path $SourcePdfs) {
    Copy-Item (Join-Path $SourcePdfs "*.pdf") $PdfsDir -Force
}

Write-Host "Concluído! Base 3W v2.0.0, ThreeWToolkit e acervo acadêmico prontos." -ForegroundColor Green
