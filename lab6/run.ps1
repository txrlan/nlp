$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (Test-Path ./local.ps1) { . ./local.ps1 }

[Console]::InputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$env:MAVEN_OPTS += ' -Dstdout.encoding=UTF-8 -Dstderr.encoding=UTF-8'
mvn -q compile exec:java
exit $LASTEXITCODE
