param(
    [Parameter(Mandatory=$true)][string]$OutputDirectory,
    [long]$HeaderOffset = 1536,
    [ValidateRange(1,8388608)][int]$MemberBytes = 11386
)

# Read only one indexed small TAR member through Windows networking.
# Never accept an ignored Range request or fall back to the multi-GB archive.
$ErrorActionPreference = 'Stop'
$taskIndex = Get-Content (Join-Path $PSScriptRoot '../data/P6_vis_rep1/acquisition.json') -Raw | ConvertFrom-Json
$taskMember = @($taskIndex.members | Where-Object { $_.header_offset -eq $HeaderOffset -and $_.size -eq $MemberBytes })
if ($taskMember.Count -ne 1 -or $taskMember[0].name -match '\.(bam|bai)$') { throw 'Expected one indexed non-BAM small member.' }
$taskOutput = [IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $taskOutput) { throw 'A fresh output directory is required.' }
[IO.Directory]::CreateDirectory($taskOutput) | Out-Null
$taskUrl = 'https://drive.usercontent.google.com/download?id=1WvsmmnYYDYwAq87ZdIw50NHOyNNwXhEp&export=download&confirm=t'
$taskStart = $HeaderOffset
$taskLength = 512 + $MemberBytes
$taskTotal = 5609369600L
$taskReceipt = [ordered]@{
    status = 'running'; url = $taskUrl; transport = 'Windows .NET HttpClient, system proxy defaults'
    member = $taskMember[0].name
    range_start = $taskStart; requested_bytes = $taskLength; maximum_payload_bytes = $taskLength + 1
    timeout_seconds = 20; bytes_received = 0; retries = 0; full_archive_fallback = $false
    scope = 'One known TAR member; downloaded bytes require subsequent header and VCF validation'
}
$taskClient = [Net.Http.HttpClient]::new()
$taskCancel = [Threading.CancellationTokenSource]::new(20000)
$taskRequest = [Net.Http.HttpRequestMessage]::new([Net.Http.HttpMethod]::Get, $taskUrl)
$taskResponse = $null
$taskStream = $null
$taskWatch = [Diagnostics.Stopwatch]::StartNew()
try {
    $taskRequest.Headers.Range = [Net.Http.Headers.RangeHeaderValue]::new($taskStart, $taskStart + $taskLength - 1)
    $taskRequest.Headers.TryAddWithoutValidation('Accept-Encoding', 'identity') | Out-Null
    $taskResponse = $taskClient.SendAsync($taskRequest, [Net.Http.HttpCompletionOption]::ResponseHeadersRead, $taskCancel.Token).GetAwaiter().GetResult()
    $taskReceipt.http_status = [int]$taskResponse.StatusCode
    $taskReceipt.final_url = $taskResponse.RequestMessage.RequestUri.AbsoluteUri
    $taskRange = $taskResponse.Content.Headers.ContentRange
    $taskReceipt.content_range = [string]$taskRange
    if ([int]$taskResponse.StatusCode -ne 206 -or $null -eq $taskRange -or
        $taskRange.Unit -ne 'bytes' -or $taskRange.From -ne $taskStart -or
        $taskRange.To -ne ($taskStart + $taskLength - 1) -or $taskRange.Length -ne $taskTotal) {
        throw 'The server did not return the exact inspected TAR range; body not downloaded.'
    }
    $taskStream = $taskResponse.Content.ReadAsStreamAsync().GetAwaiter().GetResult()
    $taskBuffer = [byte[]]::new($taskLength + 1)
    $taskReceived = 0
    while ($taskReceived -lt $taskBuffer.Length) {
        $taskRead = $taskStream.ReadAsync($taskBuffer, $taskReceived, $taskBuffer.Length - $taskReceived, $taskCancel.Token).GetAwaiter().GetResult()
        if ($taskRead -eq 0) { break }
        $taskReceived += $taskRead
        $taskReceipt.bytes_received = $taskReceived
    }
    if ($taskReceived -ne $taskLength) { throw 'Unexpected payload length.' }
    $taskTarget = Join-Path $taskOutput 'range.bin'
    [IO.File]::WriteAllBytes($taskTarget, $taskBuffer[0..($taskLength-1)])
    $taskReceipt.sha256 = (Get-FileHash -LiteralPath $taskTarget -Algorithm SHA256).Hash.ToLowerInvariant()
    $taskReceipt.status = 'downloaded_unvalidated'
} catch {
    $taskReceipt.status = 'failed'
    $taskReceipt.exception_type = $_.Exception.GetType().Name
    $taskReceipt.error = $_.Exception.Message
} finally {
    $taskReceipt.elapsed_seconds = $taskWatch.Elapsed.TotalSeconds
    if ($null -ne $taskStream) { $taskStream.Dispose() }
    if ($null -ne $taskResponse) { $taskResponse.Dispose() }
    $taskRequest.Dispose()
    $taskClient.Dispose()
    $taskCancel.Dispose()
    $taskJson = $taskReceipt | ConvertTo-Json -Depth 5
    [IO.File]::WriteAllText((Join-Path $taskOutput 'receipt.json'), $taskJson, [Text.UTF8Encoding]::new($false))
    $taskJson
}
if ($taskReceipt.status -eq 'failed') { exit 1 }
