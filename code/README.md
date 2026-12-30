SALSA: An Inter-Model Teaching Mechanism and Protocol  
Published version, December 2026  
Licensed under the SALSA Research License  
Copyright © 2026 Abdullah Mohammed

# SALSA Experiment Code

The code of the SALSA experiments on chest X-rays, described in the main [README](../README.md). It is covered by the [SALSA Research License](../LICENSE.md).

| Folder | What it holds |
| --- | --- |
| `src/salsa/` | The SALSA modules: anatomy, features, manifests, pattern groups, hints, protocol, hint test, confirmation by a further node, receiver learning, and their unit tests |
| `src/baselines/` | The methods SALSA is compared with: federated averaging, distillation and others |
| `src/experiments/` | The experiment runs, one file per question, and the summaries |
| `deploy/` | Scripts that prepare a GPU machine and run the experiments, and the fixed software versions |

## Data

No images or records are included. Each dataset is fetched from its provider and keeps its own terms.

| Dataset | Place under `$SALSA_ROOT/raw` | Access |
| --- | --- | --- |
| NIH ChestX-ray14, images reduced to 224 × 224, with `Data_Entry_2017.csv` and `BBox_List_2017_Official_NIH.csv` | `nih/x/` (images in `nih/x/images-224/images-224/`) | Public |
| NIH ChestX-ray14, original images | `nih-full/data.zip` | Public |
| Indiana University chest X-rays, with `indiana_projections.csv` and `indiana_reports.csv` | `indiana/x/` | Public |
| CheXpert Plus, a sample | `chexpert/` | Stanford AIMI, after registration. Fetch with `experiments.fetch_chexpert` and your own `REDIVIS_TOKEN` |
| VinDr-CXR, a sample | `vindr/` | PhysioNet, credentialed users who sign its data use agreement. Fetch with `experiments.fetch_vindr`, with `VINDR_SOURCE` set to your own access |

Nothing from the restricted sets may be added to this repository or shared with others.

## Running

Hardware used: one NVIDIA A10G graphics processor (24 GB), 8 vCPUs and 32 GB of memory.

```bash
export SALSA_ROOT=/path/to/work/area     # default /opt/dlami/nvme/salsa
code/deploy/setup.sh                     # folders and Python environment
code/deploy/run.sh 1                     # then 2, 3 and 4, in this order
```

Each stage builds on the results of the one before. Every stage first runs the unit tests, then its jobs one at a time, and stops at the first failure. Logs go to `$SALSA_ROOT/logs` and results to `$SALSA_ROOT/runs`. If `BUCKET` is set, both are copied to that S3 bucket after every job.

The unit tests can also be run alone, from `code/src`:

```bash
python -m pytest -q salsa
```

## Splits of the Patients

The splits are set in `src/experiments/settings.py`. Every choice was made on public findings before a set of splits was first used.

| Setting | Splits | Used for |
| --- | --- | --- |
| `SET1_SEEDS` | 3, 4, 5 | Accuracy, first set |
| `SET2_SEEDS` | 6, 7, 8 | Accuracy, second set, and confirmation by a further node of the same collection |
| `SET3_SEEDS`, `SET4_SEEDS` | 9 to 14 | Confirmation by a further node of another collection, third and fourth sets |
| `SEEDS` | 0, 1, 2 | Together with the first set, the test of hints on six divisions |
