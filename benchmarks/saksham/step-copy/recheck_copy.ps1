param([string]$Directory=$PSScriptRoot)
$ErrorActionPreference='Stop'
$rows=Import-Csv -LiteralPath (Join-Path $Directory 'copy-results.csv')
if($rows.Count -ne 14){throw 'Expected two sweeps'}
function Get-CopyMedian([double[]]$Numbers){
    if($Numbers.Count -ne 24){throw 'Need 24 triplets'}
    [Array]::Sort($Numbers)
    return ($Numbers[11]+$Numbers[12])*0.5
}
$wins=0;$sets=@{};$sums=0L
foreach($record in $rows){
    $seed=[int]$record.seed;$length=[int]$record.n
    if($sets.ContainsKey("$seed-$length") -or $seed -notin (2843,7301) -or ($length -notin (200,400,600,800,1000,1200,1400))){throw 'Unexpected shape'}
    $sets["$seed-$length"]=$true
    $sample=Import-Csv -LiteralPath (Join-Path $Directory "pair-copy-$seed.csv")|Where-Object {[int]$_.n -eq $length}
    if($sample.Count -ne 24){throw 'Wrong sample count'}
    $ref=@();$save=@();$pct=@();$jitter=@();$good=0;$idx=0;$perms=@{}
    foreach($line in $sample){
        if([int]$line.rep -ne $idx -or [int]$line.seed -ne $seed -or [int]$line.nodes -ne 16 -or ([int]$line.b -ne 2*[int]$line.a)){throw 'Invalid trial'}
        $perms[$line.order]++;$idx++
        $x=[double]$line.baseline_us;$y=[double]$line.omit_us;$z=[double]$line.control_us
        $avg=[Math]::Exp(0.5*([Math]::Log($x)+[Math]::Log($z)))
        if($y*$y -lt $x*$z){$good++}
        $ref+=$avg;$save+=($avg-$y);$pct+=100.0*($avg-$y)/$avg;$jitter+=100.0*($x-$z)/$x
    }
    foreach($perm in 'ABC','ACB','BAC','BCA','CAB','CBA'){if($perms[$perm] -ne 4){throw 'Ordering'}}
    $bytes=0L; $visits=([long]$sample[0].a)
    foreach($step in 1..199){$bytes+=2*16*$visits}
    if($bytes -ne [long]$record.avoided_bytes_199 -or $visits -ne 96*$length -or $good -ne [int]$record.wins){throw 'Byte total or wins'}
    $wins+=$good;$sums+=$bytes
    $series=@{baseline_us=$ref;saved_us=$save;pct=$pct;control_pct=$jitter}
    foreach($name in $series.Keys){
        $value=Get-CopyMedian $series[$name]
        if(![double]::IsFinite($value) -or [math]::Abs($value-[double]$record.$name) -gt 0.000000501){throw "Disagree at $seed $length $name"}
    }
}
"Independent checks passed for $wins wins in $($rows.Count*24) triplets. Bytes in the 7 illustrative 199-step cases $($sums/2)."
