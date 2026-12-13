# Polling HTTP del servidor 8768 para cerrar diagnostico 774c58e (sin cache).
# Por video: selecciona, espera wrap de bucle (completo) o tope; Office_8 x2 vueltas.
$ErrorActionPreference = 'Continue'
$base = 'http://127.0.0.1:8768'
$planes = @(
    @{ idx = 0; nombre = 'edf_jinhui_view2'; vueltas = 1 },
    @{ idx = 1; nombre = 'edf_zhong_view1'; vueltas = 1 },
    @{ idx = 2; nombre = 'mcfd_chute22_cam3'; vueltas = 1 },
    @{ idx = 3; nombre = 'le2i_Office_video_8'; vueltas = 2 },
    @{ idx = 4; nombre = 'edf_jinhui_view1'; vueltas = 1 },
    @{ idx = 5; nombre = 'edf_songsong_view1'; vueltas = 1 },
    @{ idx = 6; nombre = 'edf_songsong_view2'; vueltas = 1 }
)
foreach ($plan in $planes) {
    Invoke-RestMethod -Method Post -Uri "$base/seleccionar?i=$($plan.idx)" -TimeoutSec 10 | Out-Null
    Start-Sleep -Seconds 1
    $vueltasOk = 0; $prevT = $null; $tMax = 0.0; $maxAvisos = 0; $inicio = Get-Date
    $topeS = 900
    while (((Get-Date) - $inicio).TotalSeconds -lt $topeS -and $vueltasOk -lt $plan.vueltas) {
        try { $e = Invoke-RestMethod -TimeoutSec 5 "$base/estado" } catch { Start-Sleep 2; continue }
        $t = [double]$e.instante_s
        if ($null -ne $prevT -and $t -lt $prevT - 1.0 -and ((Get-Date) - $inicio).TotalSeconds -gt 3) {
            $vueltasOk++; $tMax = 0.0
        }
        if ($t -gt $tMax) { $tMax = $t }
        if ([int]$e.avisos_caida -gt $maxAvisos) { $maxAvisos = [int]$e.avisos_caida }
        $prevT = $t
        Start-Sleep -Milliseconds 1500
    }
    $completo = ($vueltasOk -ge $plan.vueltas)
    Write-Output ("RESULTADO {0} completo={1} vueltas={2} t_max={3:F1} avisos_polling_max={4}" -f $plan.nombre, $completo, $vueltasOk, $tMax, $maxAvisos)
}
Write-Output 'CIERRE_POLL_FIN'
