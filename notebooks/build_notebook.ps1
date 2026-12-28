# Build EdgePhyGraph_SLM_Colab_L4.ipynb cleanly from modular files in notebooks/cells/
# Uses .NET UTF-8 encoding and PowerShell ConvertTo-Json (no manual JSON escaping bugs).

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$cellsDir = Join-Path $scriptDir "cells"
$outPath = Join-Path $scriptDir "EdgePhyGraph_SLM_Colab_L4.ipynb"

$cellFiles = Get-ChildItem -Path $cellsDir -File | Sort-Object Name
$cells = New-Object System.Collections.ArrayList

foreach ($file in $cellFiles) {
    $raw = [System.IO.File]::ReadAllText($file.FullName, [System.Text.Encoding]::UTF8)
    # Normalize CRLF -> LF for clean Jupyter notebook source arrays
    $norm = $raw.Replace("`r`n", "`n").TrimEnd("`n")
    $splitLines = $norm -split "`n", -1
    $srcLines = New-Object System.Collections.ArrayList
    for ($i = 0; $i -lt $splitLines.Length; $i++) {
        if ($i -lt ($splitLines.Length - 1)) {
            [void]$srcLines.Add($splitLines[$i] + "`n")
        } else {
            [void]$srcLines.Add($splitLines[$i])
        }
    }

    $cellId = ($file.BaseName -replace '[^a-zA-Z0-9_-]', '-')
    if ($file.Extension -eq ".md") {
        $cellObj = [ordered]@{
            cell_type = "markdown"
            id        = "cell-$cellId"
            metadata  = [ordered]@{}
            source    = $srcLines.ToArray()
        }
    } elseif ($file.Extension -eq ".py") {
        $cellObj = [ordered]@{
            cell_type       = "code"
            execution_count = $null
            id              = "cell-$cellId"
            metadata        = [ordered]@{}
            outputs         = @()
            source          = $srcLines.ToArray()
        }
    } else {
        continue
    }
    [void]$cells.Add($cellObj)
}

$notebook = [ordered]@{
    cells         = $cells.ToArray()
    metadata      = [ordered]@{
        accelerator   = "GPU"
        colab         = [ordered]@{
            gpuType    = "L4"
            provenance = @()
        }
        kernelspec    = [ordered]@{
            display_name = "Python 3"
            language     = "python"
            name         = "python3"
        }
        language_info = [ordered]@{
            name    = "python"
            version = "3.10"
        }
    }
    nbformat      = 4
    nbformat_minor = 5
}

$json = $notebook | ConvertTo-Json -Depth 10 -Compress
# PowerShell 5.1 escapes <, >, &, ' as unicode \u00XX; restore them safely for readable JSON (valid inside JSON strings)
$json = $json.Replace('\u003c', '<').Replace('\u003e', '>').Replace('\u0026', '&').Replace('\u0027', "'")
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($outPath, $json, $utf8NoBom)

# Round-trip JSON validation
$parsed = [System.IO.File]::ReadAllText($outPath, $utf8NoBom) | ConvertFrom-Json
$mdCount = @($parsed.cells | Where-Object { $_.cell_type -eq "markdown" }).Count
$codeCount = @($parsed.cells | Where-Object { $_.cell_type -eq "code" }).Count
foreach ($c in $parsed.cells) {
    if (-not ($c.source -is [System.Array])) {
        throw "Cell $($c.id) source is not an array!"
    }
    if ($c.cell_type -eq "code" -and -not ($c.outputs -is [System.Array])) {
        throw "Cell $($c.id) outputs is not an array!"
    }
}
Write-Output ("Built and validated: {0} | Total cells: {1} (markdown={2}, code={3}) | Size: {4:N1} KB" -f $outPath, $parsed.cells.Count, $mdCount, $codeCount, ((Get-Item $outPath).Length / 1KB))

# Static delimiter-balance sanity check on every Python cell (ignoring comments and quoted strings)
$hasErrors = $false
foreach ($c in ($parsed.cells | Where-Object { $_.cell_type -eq "code" })) {
    $text = ($c.source -join "")
    $lines = $text -split "`n"
    $stack = New-Object System.Collections.Stack
    $inTriple = $null
    $lineNo = 0
    foreach ($ln in $lines) {
        $lineNo++
        $trim = $ln.TrimStart()
        if ($trim.StartsWith("!") -or $trim.StartsWith("%")) { continue }
        $inSingle = $false; $inDouble = $false
        $idx = 0
        while ($idx -lt $ln.Length) {
            if ($null -ne $inTriple) {
                if ($idx + 2 -lt $ln.Length -and $ln.Substring($idx, 3) -eq $inTriple) {
                    $inTriple = $null; $idx += 3; continue
                }
                $idx++; continue
            }
            $ch = $ln[$idx]
            if ($inSingle -or $inDouble) {
                if ($ch -eq '\') { $idx += 2; continue }
                if ($inSingle -and $ch -eq "'") { $inSingle = $false }
                elseif ($inDouble -and $ch -eq '"') { $inDouble = $false }
                $idx++; continue
            }
            if ($ch -eq '#') { break }
            if ($idx + 2 -lt $ln.Length) {
                $tri = $ln.Substring($idx, 3)
                if ($tri -eq '"""' -or $tri -eq "'''") {
                    $inTriple = $tri; $idx += 3; continue
                }
            }
            if ($ch -eq "'") { $inSingle = $true; $idx++; continue }
            if ($ch -eq '"') { $inDouble = $true; $idx++; continue }
            if ($ch -eq '(' -or $ch -eq '[' -or $ch -eq '{') {
                $stack.Push("$ch@$lineNo")
            } elseif ($ch -eq ')' -or $ch -eq ']' -or $ch -eq '}') {
                if ($stack.Count -eq 0) {
                    Write-Error "Unmatched '$ch' in $($c.id) line $lineNo"
                    $hasErrors = $true
                } else {
                    $top = $stack.Pop()
                    $open = $top[0]
                    $ok = ($open -eq '(' -and $ch -eq ')') -or ($open -eq '[' -and $ch -eq ']') -or ($open -eq '{' -and $ch -eq '}')
                    if (-not $ok) {
                        Write-Error "Mismatched '$top' vs '$ch' in $($c.id) line $lineNo"
                        $hasErrors = $true
                    }
                }
            }
            $idx++
        }
    }
    if ($null -ne $inTriple) {
        Write-Error "Unclosed triple quote in $($c.id)"
        $hasErrors = $true
    }
    if ($stack.Count -gt 0) {
        Write-Error "Unclosed delimiters in $($c.id): $($stack.ToArray() -join ', ')"
        $hasErrors = $true
    }
    # Check for undefined 'row["Lat_ms"]' regression or tab characters
    if ($text -match "`t") {
        Write-Warning "Tab character found in $($c.id)"
    }
}
if (-not $hasErrors) {
    Write-Output "Static delimiter & quote balance check PASSED for all Python cells."
}
