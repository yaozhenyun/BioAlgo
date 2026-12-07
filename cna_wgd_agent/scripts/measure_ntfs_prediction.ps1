param(
    [Parameter(Mandatory=$true)][string]$Directory,
    [Parameter(Mandatory=$true)][string]$Report
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Report) { throw 'Fresh report path required' }
Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
public static class PredictionAllocation {
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    private static extern uint GetCompressedFileSizeW(string name, out uint high);
    public static ulong GetBytes(string path) {
        uint high;
        uint low = GetCompressedFileSizeW(path, out high);
        int error = Marshal.GetLastWin32Error();
        if (low == 0xffffffff && error != 0) throw new Win32Exception(error);
        return ((ulong)high << 32) | low;
    }
}
'@
$root = (Get-Item -LiteralPath $Directory).FullName
$rows = foreach ($name in @('relative_cna.bin','callable_mask.bin','observation_indices.npy','gene_indices.npy')) {
    $item = Get-Item -LiteralPath (Join-Path $root $name)
    [pscustomobject]@{
        file = $name
        logical_bytes = $item.Length
        allocated_bytes = [PredictionAllocation]::GetBytes($item.FullName)
        ntfs_compressed = [bool]($item.Attributes -band [IO.FileAttributes]::Compressed)
    }
}
$result = [ordered]@{
    status = 'measured'
    directory = $root
    directory_compressed = [bool]((Get-Item -LiteralPath $root).Attributes -band [IO.FileAttributes]::Compressed)
    measurement = 'Windows GetCompressedFileSizeW; per-file allocated bytes, no claim about other datasets'
    files = @($rows)
    logical_bytes = ($rows | Measure-Object -Property logical_bytes -Sum).Sum
    allocated_bytes = ($rows | Measure-Object -Property allocated_bytes -Sum).Sum
    hard_links_deduplicated = $false
}
$json = $result | ConvertTo-Json -Depth 5
[IO.File]::WriteAllText($Report, $json + [Environment]::NewLine)
$json
