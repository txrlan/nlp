$ErrorActionPreference = 'Stop'
$modelDir = Join-Path $PSScriptRoot 'model'
$wslDistro = $null
if (Test-Path "$PSScriptRoot/local.ps1") { . "$PSScriptRoot/local.ps1" }

$command = 'docker'
$prefix = @()
if ($wslDistro) {
    wsl.exe -d $wslDistro -u root -- systemctl start docker
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $command = 'wsl.exe'
    $prefix = @('-d', $wslDistro, '-u', 'root', '--', 'docker')
} elseif (!(Test-Path "$modelDir/config.json")) {
    throw "В каталоге $modelDir нет config.json. Скачай модель по инструкции в README.md."
}

& $command @prefix run --rm --name lab6-vllm --gpus all --ipc=host `
    -p 127.0.0.1:8000:8000 `
    -v "${modelDir}:/model:ro" `
    -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 `
    vllm/vllm-openai:v0.10.2 `
    --model /model --served-model-name qwen `
    --gpu-memory-utilization 0.50 --swap-space 1 --enforce-eager `
    --max-model-len 8192 --max-num-seqs 1 --max-num-batched-tokens 1024 `
    --enable-auto-tool-choice --tool-call-parser hermes
exit $LASTEXITCODE
