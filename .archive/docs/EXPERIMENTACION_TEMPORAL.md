# Temporal dataset and pose-prediction experiments

The experimental pipeline keeps extracted JPG frames outside the YOLO training
dataset. It preserves source frame indices and timestamps, event metadata, split
assignment, source hashes, and per-image checksums. Direct video inference
remains available when image files are not needed.

## Estimate before extraction

Run the CPU-only estimate first:

```powershell
$env:PYTHONPATH = "src"
python -B scripts/preparar_dataset_temporal.py --mode estimate --split both
```

The estimate resolves only train/val events allowed by
`data/manifests/keypoints_l1280_split_v4.csv`. It reports source availability,
dimensions, native cadence, sampled-frame counts, representative JPEG sizes,
metadata overhead, and arithmetic runtime scenarios. To measure representative
JPEG sizes, it decodes and encodes a bounded sample in memory; it does not save
images or run pose inference. Runtime scenarios are not hardware benchmarks.

## Extract frames (deferred)

When extraction is authorized, write to the dedicated temporal output root:

```powershell
$env:PYTHONPATH = "src"
python -B scripts/preparar_dataset_temporal.py `
  --mode extract `
  --split both `
  --sample-fps 8 `
  --jpeg-quality 95 `
  --output-root artifacts/temporal_dataset
```

The default output is `artifacts/temporal_dataset`; it is separate from the
YOLO training data. Each event has a JSONL manifest and JPGs. A completed
event is checksum-verified before reuse. Partial ledgers can resume; conflicting
or damaged content fails closed rather than being overwritten.

URFall frames are read directly from the source ZIP and timestamped from their
CSV sidecar. Untimed PNGs are not assigned synthetic timestamps. If any selected
URFall sequence lacks complete timestamp coverage, extraction stops before
writing any event; the current audit found 20 untimed PNGs in
`urfall__adl-37`.

The missing times were not recoverable from the local source files. The only
event-specific files found were the ZIP and its CSV sidecar. All 350 PNGs have
PNG `tIME` metadata, but it is whole-second file metadata: across the first and
last sidecar-matched images it spans 78 seconds while the sidecar spans 11.117
seconds. It is not a reliable per-frame capture clock. Therefore, exclude this
event explicitly when producing the full temporal dataset. The source audit
also found four LE2I Coffee_room_01 clips whose decoded durations are shorter
than the manifest durations by more than two source-frame intervals; local
evidence does not distinguish an intentional segment boundary from truncation.
These four are excluded from this temporal dataset only, by explicit user
authorization:

```powershell
python -B scripts/preparar_dataset_temporal.py `
  --mode extract `
  --split both `
  --exclude-event-id urfall__adl-37 `
  --exclude-event-reason "urfall__adl-37=Original per-frame capture timestamps could not be recovered; PNG modification times are not a reliable capture clock." `
  --exclude-event-id le2i__Coffee_room_01_video_3 `
  --exclude-event-reason "le2i__Coffee_room_01_video_3=Decoded duration is shorter than the declared duration by more than two source-frame intervals; the clip boundary versus truncation could not be established locally." `
  --exclude-event-id le2i__Coffee_room_01_video_30 `
  --exclude-event-reason "le2i__Coffee_room_01_video_30=Decoded duration is shorter than the declared duration by more than two source-frame intervals; the clip boundary versus truncation could not be established locally." `
  --exclude-event-id le2i__Coffee_room_01_video_46 `
  --exclude-event-reason "le2i__Coffee_room_01_video_46=Decoded duration is shorter than the declared duration by more than two source-frame intervals; the clip boundary versus truncation could not be established locally." `
  --exclude-event-id le2i__Coffee_room_01_video_5 `
  --exclude-event-reason "le2i__Coffee_room_01_video_5=Decoded duration is shorter than the declared duration by more than two source-frame intervals; the clip boundary versus truncation could not be established locally." `
  --sample-fps 8 `
  --jpeg-quality 95 `
  --output-root artifacts/temporal_dataset
```

The exclusion is written to that dataset's `dataset_manifest.json`; it does not
edit either original CSV manifest. Extracted-image inference and evaluation
must use the full dataset manifest and will honor its included/excluded event
assignments. A limited pilot is not accepted as a full inference input.
Each exclusion has its own persisted reason. The complete event-level audit and
the final dataset/split/class distribution are written to `extraction_report.json`
inside the generated dataset directory.

## Bounded extraction pilot

The pilot requires explicit train/val event IDs and limits frames per event.
It writes only to the approved temporary directory, runs at Windows IDLE
priority on one logical CPU, and verifies checksums, JPG decoding, original
dimensions, frame indices, and source timestamps:

```powershell
$env:PYTHONPATH = "src"
python -B scripts/preparar_dataset_temporal.py `
  --mode pilot `
  --split both `
  --event-id gmdcsa24__Subject_1_ADL_01 `
  --event-id urfall__adl-01 `
  --max-frames-per-event 24 `
  --sample-fps 8 `
  --jpeg-quality 95 `
  --pilot-output-root "$env:LOCALAPPDATA\Temp\opencode\fall-monitor-temporal-pilot"
```

The observed pilot processed 48 images (24 per source type) in 1.49 seconds
(32.22 images/s) on one logical CPU; separate full readback verification took
2.364 seconds. All 48 JPGs decoded, matched their checksums and original
dimensions, and preserved source indices/timestamps. This is a small sample,
not a full-dataset performance guarantee.

## Cache pose predictions

Choose either input mode after the specialized weights are ready:

```powershell
python -B scripts/cache_video_predictions.py `
  --weights path/to/best.pt `
  --input-mode direct-video `
  --batch-size 1 `
  --split both
```

Or, after the separate image dataset has been extracted:

```powershell
python -B scripts/cache_video_predictions.py `
  --weights path/to/best.pt `
  --input-mode extracted-images `
  --temporal-dataset-id <dataset-id> `
  --batch-size 1 `
  --split both
```

`--batch-size` defaults to 1. Larger batches are supported for extracted-image
or video frames; choose a size only after checking ordered frame association,
prediction parity, and available GPU memory. The batch size is part of the
cache identity, so caches from different batch settings are never mixed.

The cache identity includes the weights SHA-256, inference settings, selected
event assignments, input mode, and temporal dataset ID where applicable. Each
sampled frame is stored, including empty detections, with boxes, confidence,
17 keypoints, and source timestamp. The CLI rejects splits other than train or
val; do not use test, holdout, or test_real for calibration.

## Calibrate and compare rule variants

Calibration runs only on train; final comparison runs only on val:

```powershell
python -B scripts/evaluar_reglas_cacheadas.py `
  --mode calibrate `
  --cache-id <cache-id>

python -B scripts/evaluar_reglas_cacheadas.py `
  --mode evaluate `
  --cache-id <cache-id>
```

The configured variants are baseline, pose eligibility only, association only,
and both combined (`configs/experimental_rules.json`). Reports use event-level
`fall`/`not_fallen` labels, count `mixed` separately, and include abstention and
coverage. They do not measure per-frame posture accuracy because human
per-frame posture labels are unavailable. The script reports all configured
variants; it does not select a winner automatically.

For train-only error analysis, pass
`--failure-analysis-output <path.json>` together with `--mode calibrate`.
The sidecar contains separate false-negative and false-positive event records,
including fall-state, raw-posture and tracking-reason counts plus a compact
trace of observed posture, tracking continuity, and state/reason transitions.
The option is rejected in `evaluate` mode so it cannot be used to inspect
validation data through this diagnostic path.

## Source audit and authorized extraction

The CPU source audit covered the 808 events remaining after the explicit
`urfall__adl-37` exclusion: 674 train and 134 val, with 753 videos and 55
timestamped URFall sequences. No sources were missing and all 55 retained
URFall sequences had complete timestamp coverage.

The audit recorded 507 video-header count entries that were absent or differed
from the manifest: 432 had no `n_frames_source`, and 75 non-empty declared
counts differed. The 75 are FallVision entries; decoded counts matched their
container counts and declared durations remained within two frame intervals.
The full event-level values are preserved in the generated
`extraction_report.json`.

Twenty-two GMDCSA24 clips had PTS intervals flagged as greater than twice their
median interval. Their PTS remained strictly increasing; maximum gaps were
approximately 64–128 ms, below the existing 350 ms continuity limit. These
events remain included with their original timestamps; no timestamp repair or
interpolation was applied. All 22 event records are in the audit report.

Four LE2I clips had unresolved duration differences, so the user explicitly
authorized excluding them from this temporal dataset only:

| Event | Declared duration | Decoded duration | Difference |
|---|---:|---:|---:|
| `le2i__Coffee_room_01_video_3` | 12.354 s | 12.160 s | 0.194 s |
| `le2i__Coffee_room_01_video_30` | 6.421 s | 5.800 s | 0.621 s |
| `le2i__Coffee_room_01_video_46` | 11.820 s | 11.680 s | 0.140 s |
| `le2i__Coffee_room_01_video_5` | 7.540 s | 7.240 s | 0.300 s |

The original manifests, YOLO training dataset, and model weights are not
modified. With those four events plus `urfall__adl-37` excluded, the authorized
target is 804 events (670 train, 134 val). The estimate is 89,386 sampled JPGs
and approximately 9.983 GiB including estimated metadata; this is a bounded
estimate, not the final extracted count.

| Dataset | Split | Class | Events |
|---|---|---|---:|
| GMDCSA24 | train | fall | 37 |
| GMDCSA24 | train | not_fallen | 38 |
| GMDCSA24 | val | fall | 24 |
| GMDCSA24 | val | not_fallen | 24 |
| edf | train | fall | 6 |
| edf | val | fall | 2 |
| fallvision | train | fall | 162 |
| fallvision | train | not_fallen | 159 |
| le2i | train | fall | 68 |
| le2i | train | not_fallen | 39 |
| le2i | val | fall | 30 |
| mcfd | train | fall | 120 |
| mcfd | val | fall | 40 |
| urfall | train | mixed | 18 |
| urfall | train | not_fallen | 23 |
| urfall | val | mixed | 6 |
| urfall | val | not_fallen | 8 |

The extraction completed at Windows IDLE priority on one logical CPU; OpenCV
was restricted to one thread and no GPU was used. The final dataset contains
89,394 JPGs (10,933,609,468 bytes) across 804 events. Verification checked all
804 source hashes and complete event ledgers, sampled indices and timestamps
against the source, monotonicity and continuity, and every image checksum,
decode, and original dimensions. All 75 decoded-frame-count warnings match the
source audit. The 18,301 records in the previous partial dataset were verified
against matching final records and their image hashes; its directory remains
preserved. The detailed distribution, exclusions, source audit, and verification
are recorded in `extraction_report.json`. No inference, calibration, or commit
was performed.
