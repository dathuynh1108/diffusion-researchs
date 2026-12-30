# Moving local face studies between machines

Use Python 3.11 or later from the repository root. The transfer commands use the
standard library and local files only. Keep the same Git revision on both machines.
The repository provides the tracked source. The private copy supplies selected
files under the ignored `runs/` and `data/` directories.

## Choose what to move

Repeat `--profile` for each group you need. Every group is opt-in.

| Profile | Included files |
| --- | --- |
| `benchmarks` | Snapshot files in `runs/benchmarks` plus selected scoring scripts, tables, evaluation JSON, plots and reports in `runs/face-full` and `runs/face-long` |
| `checkpoints` | Run metadata, epoch records, shared warmups and best/final checkpoint files in both studies’ `results/` directories for seeds 42–44 |
| `data` | Prepared manifests and numeric PNG image paths in `data/face-pilot-v1` and `data/face-long-eval-v1` |
| `digiface` | Named DigiFace subject ZIP files in `data/digiface1m/archives` |
| `ms1mv2` | `data/ms1mv2/faces_emore.zip` and its local manifest |

Use `benchmarks` alone to review existing results. To reproduce the fixed-epoch
evaluation, combine `benchmarks`, `checkpoints` and `data`. The two archive groups
are optional. Include datasets only on machines authorized to hold them.

The tool selects existing files by name. Each requested group must have at least
one eligible file. A successful verification confirms the inventoried bytes.
It cannot establish whether training finished before the inventory was taken.
Freeze the source tree during transfer and use trusted, private storage.
Raw training and transfer tar files, rental logs, connection details, offer files
and cloud launch scripts are excluded. Some historical report links to these
excluded files will be unavailable.

## Copy via a private drive

In these PowerShell examples, replace `E:/` with a private local drive or mount
point. Use a fresh directory on the drive. Use a filesystem supporting files
larger than 4 GB if copying MS1MV2.

On the source machine, record the revision and create a manifest outside the
repository. Each record contains a relative path, byte count and SHA-256 digest.

```powershell
git rev-parse HEAD
python -m face.transfer create E:/face.local.json --profile benchmarks --profile checkpoints --profile data
Get-FileHash E:/face.local.json -Algorithm SHA256
python -m face.transfer copy E:/face.local.json E:/payload
python -m face.transfer verify E:/face.local.json --root E:/payload
```

Keep the manifest digest separately. On the destination machine, start from a
clean checkout of the recorded revision and compare the digest with the original.
Copy the files into that checkout, then verify the destination.

```powershell
git rev-parse HEAD
Get-FileHash E:/face.local.json -Algorithm SHA256
python -m face.transfer copy E:/face.local.json . --root E:/payload
python -m face.transfer verify E:/face.local.json
```

The copy command streams each file and checks its digest. It refuses existing
target files, symlinks and Windows junctions. Use a new destination for a retry
after an interruption. Verification rejects missing, changed or extra files in
the selected allowlists. Other local files are ignored. Checkpoints are opaque
bytes throughout the transfer. Use only trusted sources for later evaluation.

## Optional evaluation

With the study dependencies installed, run the long comparison with a new output
path to preserve the copied evaluation. The default short panel comes from
`runs/face-full`. This command runs inference and bootstrap scoring.

```powershell
python -B -m face.studies.score --root runs/face-long --data data/face-long-eval-v1 --device cuda --output runs/face-long/recheck.local.json
```

Keep the manifest, drive contents and any new outputs private. The transfer
commands do not upload files, create archives or change Git tracking.
