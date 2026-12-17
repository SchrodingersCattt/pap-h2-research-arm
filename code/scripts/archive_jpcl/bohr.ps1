# Run from the project root. Only verified ledger names and finished jobs are used.
$ErrorActionPreference = 'Stop'
$base = 'RAW_DATA_JPCL/fig_s20'
$queue = Import-Csv "$base/job_ids.csv" | Where-Object { $_.status -eq 'Finished' }
$dest = "$base/files/bohr"
New-Item -ItemType Directory -Path $dest -Force | Out-Null
foreach ($job in $queue) {
    $number = $job.bohr_id
    if ($number -notmatch '^\d+$') {throw 'Invalid Bohr ID'}
    $zip = "$dest/$number/out.zip"
    if (Test-Path -LiteralPath "$dest/$number/verified.json") {continue}
    try {
        if (!(Test-Path -LiteralPath $zip)) {
            $result = bohr job download $number --out $dest | ConvertFrom-Json
            if (!$result.ok) {
                Write-Output "$(Get-Date -Format s) $number $($result.error.code)"
                continue
            }
        }
        if (!(Test-Path -LiteralPath $zip)) {throw 'Missing out.zip'}
        $names = python -c "import sys,zipfile;z=zipfile.ZipFile(sys.argv[1]);assert z.testzip() is None;print(sum(n.split('/')[-1]=='cp2k.out' and z.getinfo(n).file_size>0 for n in z.namelist()))" $zip
        if ($LASTEXITCODE -ne 0) {throw 'Archive verification failed'}
        $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash
        @{bohr_id=$number;internal_id=$job.internal_id;sha256=$hash;cp2k_out_count=[int]$names} | ConvertTo-Json | Set-Content "$dest/$number/verified.json"
        Write-Output "$(Get-Date -Format s) $number verified cp2k.out=$names"
    } catch { Write-Output "$(Get-Date -Format s) $number failed $($_.Exception.GetType().Name)" }
}
Write-Output 'PASS ENDED'
