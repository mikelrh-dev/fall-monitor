param([int]$Idx, [int]$TopeS = 120, [int]$Vueltas = 1)
$ErrorActionPreference = 'Continue'
$base = 'http://127.0.0.1:8769'
Invoke-RestMethod -Method Post -Uri "$base/seleccionar?i=$Idx" -TimeoutSec 10 | Out-Null
Start-Sleep -Seconds 1
$vueltasOk = 0; $prevT = $null; $maxAvisos = 0; $maxPerm = 0; $inicio = Get-Date; $tUlt = 0.0
while (((Get-Date) - $inicio).TotalSeconds -lt $TopeS -and $vueltasOk -lt $Vueltas) {
    try { $e = Invoke-RestMethod -TimeoutSec 5 "$base/estado" } catch { Start-Sleep 2; continue }
    $t = [double]$e.instante_s; $tUlt = $t
    if ($null -ne $prevT -and $t -lt $prevT - 1.0 -and ((Get-Date) - $inicio).TotalSeconds -gt 3) {
        $vueltasOk++
    }
    if ([int]$e.avisos_caida -gt $maxAvisos) { $maxAvisos = [int]$e.avisos_caida }
    if ([int]$e.avisos_permanencia -gt $maxPerm) { $maxPerm = [int]$e.avisos_permanencia }
    $prevT = $t
    Start-Sleep -Milliseconds 1200
}
Write-Output ("IDX={0} completo={1} vueltas={2} t_ult={3:F1} avisos_poll={4} perm_poll={5}" -f $Idx, ($vueltasOk -ge $Vueltas), $vueltasOk, $tUlt, $maxAvisos, $maxPerm)
