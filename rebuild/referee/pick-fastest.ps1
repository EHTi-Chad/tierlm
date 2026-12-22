# Times each new kernel of the ggml-free Qwen4 step on this PC's card and keeps the ones that help: the code prompt in
# human.txt, 2,000 tokens with the drafter, milliseconds a check. Each switch is tried on top of the ones kept so far.
# Writes the kept ones into the preview's start file and a table to fastest.txt. Changes nothing else.
param([string]$Logits, [string]$Model, [string]$Text, [string]$Start, [string]$Out, [int]$Tokens = 2000, [int]$TimeoutS = 240)
$ErrorActionPreference = 'Stop'
$report = New-Object System.Collections.Generic.List[string]
function Say($s) { Write-Host $s; $report.Add($s) }

function Run-One([string]$name, [hashtable]$sw) {
    $si = New-Object System.Diagnostics.ProcessStartInfo
    $si.FileName = $Logits
    $si.Arguments = '"' + $Model + '" --gen-spec ' + $Tokens + ' 1'
    $si.UseShellExecute = $false; $si.RedirectStandardOutput = $true; $si.RedirectStandardError = $true
    # only the switches tried here: any left in this window's environment would change the comparison
    foreach ($k in @($si.EnvironmentVariables.Keys)) { if ($k -like 'TIERLM_*') { $si.EnvironmentVariables.Remove($k) } }
    $si.EnvironmentVariables['TIERLM_ENGINE'] = '2'
    $si.EnvironmentVariables['TIERLM_Q4X_ACCEPT'] = '1'
    $si.EnvironmentVariables['TIERLM_TEXT'] = $Text
    $si.EnvironmentVariables['TIERLM_TEXT_SPECIAL'] = '1'
    $si.EnvironmentVariables['TIERLM_TIMING'] = '1'
    foreach ($k in $sw.Keys) { $si.EnvironmentVariables[$k] = $sw[$k] }
    $p = [System.Diagnostics.Process]::Start($si)
    $eo = $p.StandardOutput.ReadToEndAsync(); $ee = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit($TimeoutS * 1000)) {
        try { $p.Kill() } catch {}
        return @{ ok = $false; why = "no answer after $TimeoutS s" }
    }
    $p.WaitForExit()
    $err = $ee.Result; $null = $eo.Result
    [System.IO.File]::WriteAllText((Join-Path $Out "$name.txt"), $err)
    if ($p.ExitCode -ne 0) { return @{ ok = $false; why = "it stopped with an error (code $($p.ExitCode))" } }
    $inv = [System.Globalization.CultureInfo]::InvariantCulture
    $t = [regex]::Match($err, 'time: reply (\d+) tokens ([\d.]+) s')
    $s = [regex]::Match($err, 'steps (\d+), drafted (\d+), accepted (\d+)')
    if (-not $t.Success -or -not $s.Success -or [int]$s.Groups[1].Value -eq 0) { return @{ ok = $false; why = 'no timing came back' } }
    $sec = [double]::Parse($t.Groups[2].Value, $inv); $n = [int]$s.Groups[1].Value
    return @{ ok = $true; ms = 1000.0 * $sec / $n; tps = [double]$t.Groups[1].Value / $sec; kept = [double]$s.Groups[3].Value / $n }
}
function Line($name, $r, $note) {
    if ($r.ok) { Say ("  {0,-26} {1,6:N2} ms a check  {2,6:N1} tok/s  {3,4:N2} guesses kept a check  {4}" -f $name, $r.ms, $r.tps, $r.kept, $note) }
    else { Say ("  {0,-26} {1}: left off" -f $name, $r.why) }
}

New-Item -ItemType Directory -Force -Path $Out | Out-Null
Say 'Timing the new kernels on this card (greedy, code prompt; the app with your settings will differ):'
$null = Run-One 'warm-up' @{}
$best = Run-One 'today' @{}
Line 'as before' $best ''
if (-not $best.ok) { Say 'The usual kernels did not run, so nothing was switched on.'; $report | Set-Content (Join-Path $Out 'fastest.txt'); exit 1 }
$base = $best; $keep = [ordered]@{}
$tries = @(
    @('one-launch mixer',      'TIERLM_Q4X_HC_READ', '1'),
    @('pipelined experts',     'TIERLM_Q4X_EXP2',    '1'),
    @('early-loading router',  'TIERLM_Q4X_ROUTER2', '1'),
    @('new dense products',    'TIERLM_Q4X_DENSE2',  '1'),
    @('without tensor cores',  'TIERLM_Q4X_TC',      '0'))
foreach ($t in $tries) {
    $sw = @{}; foreach ($k in $keep.Keys) { $sw[$k] = $keep[$k] }
    $sw[$t[1]] = $t[2]
    $r = Run-One $t[1] $sw
    $note = ''
    if ($r.ok) {
        if ($r.kept -lt 0.85 * $base.kept) { $note = 'WRONG OUTPUT? far fewer guesses kept: left off' }
        elseif ($r.ms -lt 0.99 * $best.ms) { $note = 'faster: ON'; $keep[$t[1]] = $t[2]; $best = $r }
        else { $note = 'not faster: off' }
    }
    Line $t[0] $r $note
}
Say ("Result: {0:N2} -> {1:N2} ms a check" -f $base.ms, $best.ms)
$lines = New-Object System.Collections.Generic.List[string]
foreach ($l in [System.IO.File]::ReadAllLines($Start)) {
    if ($l -match '^set "TIERLM_Q4X_(HC_READ|EXP2|ROUTER2|DENSE2|TC)=') { continue }
    $lines.Add($l)
    if ($l -match '^set "TIERLM_ENGINE=2"') { foreach ($k in $keep.Keys) { $lines.Add('set "' + $k + '=' + $keep[$k] + '"') } }
}
[System.IO.File]::WriteAllLines($Start, $lines, (New-Object System.Text.ASCIIEncoding))
$report | Set-Content (Join-Path $Out 'fastest.txt')
exit 0
