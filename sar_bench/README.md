# SAR ship backbone benchmark (FUSAR-Ship)

Goal: compare VGG-11, ResNet-18, DenseNet-121, EfficientNetV2-S and ConvNeXt-T under one fixed,
reproducible protocol, so the backbone is the only thing that changes.

## Result summary (pilot study)
Mean macro-F1 over 5 folds (seeds averaged inside each fold first):

| model | macro-F1 |
|---|---|
| ConvNeXt-T | 0.699 |
| ResNet-18 | 0.669 |
| EfficientNetV2-S | 0.660 |
| DenseNet-121 | 0.656 |
| VGG-11 | 0.640 |

- Decision rule applied: best mean macro-F1, models within one std tied, cheapest tied model wins.
  **ResNet-18 was selected** (CPU latency 16.7 ms, against about 38 ms for the two other tied backbones).
- Fishing is the weakest class (recall 0.502-0.572). Most errors are fishing <-> cargo.
- Split effect (ResNet-18, fold 0, 3 seeds): random split 0.739 vs grouped split 0.690 (difference 0.049).
- Differences between the top models are small compared with the fold-to-fold spread. Do not read the
  ranking as final (see "Known limits").

## Files
| file | what it does |
|---|---|
| `prep.py` | chips -> one cached `.npz` (log + percentile stretch, centre crop, resize) and fixed folds |
| `bench.py` | one training run (model, fold, seed, lr) -> one row appended to `results.csv` |
| `run_all.py` | the whole study: learning-rate sweep, then final runs; resumable |
| `cost.py` | parameters, FLOPs, CPU/GPU latency -> `cost.csv` |
| `summarize.py` | tables, plots and the decision summary -> `report/` |

## Frozen recipe
The input size was chosen from ResNet-18 diagnostics on fold 0 (see "Known limits" for the caveat).

- Classes: category level, **Cargo / Fishing / Tanker** (2,114 / 789 / 248 = 3,151 chips).
- Input: **192-pixel centre crop at native resolution** (no resizing), 1 channel.
- **10 epochs**, batch size 32 on GPU, class weights `sqrt`, ImageNet-1k pretrained weights (**pretrained only**).
- Learning-rate sweep 1e-4 / 3e-4 / 1e-3 on fold 0 (validation F1), then 5 folds x 3 seeds at each model's best lr.
- Do not change these after seeing model-vs-model results.

## Setup
```bash
pip install -r requirements.txt
```
Put these files next to the `FUSAR_Ship1.0` folder and run everything from that folder.

## Run
```bash
# 1. cache the data (the settings below are the frozen recipe; --crop/--size 192 are the defaults)
python sar_bench/prep.py --root FUSAR_Ship1.0 --level category --classes Cargo Fishing Tanker \
    --crop 192 --size 192 --out cache_c192.npz

# 2. the study: use a GPU. Resumable: rerun the same command after an interruption.
python sar_bench/run_all.py --data cache_c192.npz --stage sweep --batch-size 32
python sar_bench/run_all.py --data cache_c192.npz --stage final --batch-size 32 --seeds 0 1 2

# 3. cost on the hardware you care about (e.g. your laptop CPU), then the report
python sar_bench/cost.py --size 192
python sar_bench/summarize.py --results results.csv --cost cost.csv --outdir report
```

### Optional extras
```bash
# leakage comparison: same chips, plain random split (use a separate results file!)
python sar_bench/prep.py --root FUSAR_Ship1.0 --level category --classes Cargo Fishing Tanker --out cache_random.npz --split random
python sar_bench/bench.py --data cache_random.npz --model resnet18.a1_in1k --init pretrained --epochs 10 --out results_random.csv

# small from-scratch ablation (needs many more epochs; do it for ResNet-18 and the winner only)
python sar_bench/run_all.py --data cache_c192.npz --stage all --models resnet18.a1_in1k --inits scratch --epochs 30 \
    --folds 0 1 --seeds 0 --out results_scratch.csv
```

## Protocol (what is held fixed)
- Same cached pixels, same folds, same validation split for every model.
- Same recipe: AdamW (wd 0.05), 1 warm-up epoch then cosine decay, class-weighted cross-entropy
  (`--class-weight sqrt` by default: weight = 1/sqrt(class count); `inv` is stronger, `none` is off),
  flips + shifts up to 8 px, batch size and epochs identical for all models.
- Equal tuning budget: every model gets the same learning-rate sweep on fold 0, judged on the **validation** split.
  The test part of each fold is evaluated once, with the best-validation-epoch weights.
- A fold is one complete split into train, validation and test parts.
- Pretrained weights are pinned by timm tag (all ImageNet-1k).
- Primary metric: macro-F1. Reported as mean +- std over folds (seeds are averaged inside each fold first).
- Decision rule (fixed before looking at results): best mean macro-F1; models within one std of the best are
  treated as tied; among ties pick the cheapest (CPU latency).

## Notes
- Results files record the class-weight setting; a results file from an older version of the scripts is rejected
  with a clear message (use a new `--out`).
- Cache and results files are written to the current folder.

## Known limits - read before trusting a ranking
- `meta.csv` has no scene ID. Scenes are approximated by (look angle, pixel size, polarisation) and ships by MMSI.
  `prep.py --group-by auto` links chips by both, and falls back to scene only, then MMSI only, if the groups are too
  coarse to build balanced folds. On FUSAR-Ship it falls back to scene only. As a result, **6.8-13.2% of the test chips
  in each fold share an MMSI with training or validation chips of the same fold.** State this in any write-up.
- The split matters: the random split gave 0.739 and the grouped split 0.690 (ResNet-18, fold 0, 3 seeds).
  Scores from a random split are therefore too optimistic.
- The crop size (192) was chosen using the fold-0 test score of ResNet-18. Fold 0 is therefore not fully
  independent for that one choice. The learning rate is chosen on validation only.
- With ~3k chips and a rare class (Tanker, 248 chips), differences below about one std are noise; fold-to-fold spread is large.
- Results are for one dataset (FUSAR-Ship). The recipe was frozen on ResNet-18 diagnostics, which may favour that model.
- GPU runs are not bit-for-bit reproducible unless you pass `--deterministic` (slower).
- Pretrained weights come from the timm/Hugging Face hub; the first run downloads them (internet needed once).
- Confirm the ranking on a second dataset (e.g. OpenSARShip) before building on the winner.
- If a pretrained model fails with a first-layer / channel error, add `--in-chans 3`.
