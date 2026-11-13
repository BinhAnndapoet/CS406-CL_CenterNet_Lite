# CL-CenterNet-Lite

PyTorch implementation of the method proposed in
`CL_CenterNet_Lite_De_Xuat_CS406.md`: a lightweight, anchor-free detector for
localizing lung opacities in chest X-rays. Every model component is initialized
randomly; the code never downloads pretrained weights.

## 1. Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Prepare data

The input annotation file may use the original RSNA columns
`patientId,x,y,width,height,Target`, or the canonical columns
`image_id,x1,y1,x2,y2`. Images can be PNG, JPG, TIFF, BMP, or DICOM.

```bash
python scripts/audit_dataset.py \
  --annotations data/raw/stage_2_train_labels.csv \
  --images-dir data/raw/stage_2_train_images \
  --output-dir results/data_audit

python scripts/make_splits.py \
  --annotations data/raw/stage_2_train_labels.csv \
  --images-dir data/raw/stage_2_train_images \
  --output data/splits.csv \
  --train 0.70 --val 0.15 --test 0.15 --seed 42
```

If the preprocessed dataset includes masks, add `--masks-dir <directory>` to
the audit command. The report flags masks whose connected components are filled
rectangles, which helps distinguish box-derived masks from segmentation masks.

The generated `data/splits.csv` has one or more rows per image and a `split`
column. Patient groups are disjoint. Edit `data.annotations` and
`data.images_dir` in the YAML files if different paths are used.

## 3. Train

```bash
python -m src.train --config configs/e0_centernet.yaml
python -m src.train --config configs/e1_early_fusion.yaml
python -m src.train --config configs/e2_giou.yaml
python -m src.train --config configs/e3_full.yaml
```

At startup, the program computes normalization statistics only from the train
split and stores them next to the checkpoint. Outputs are written below
`results/<experiment>/`: `best.pt`, `last.pt`, `history.csv`, configuration,
normalization statistics, and validation metrics.

To resume a run:

```bash
python -m src.train --config configs/e3_full.yaml \
  --resume results/e3_full/last.pt
```

For a small overfit sanity run:

```bash
python scripts/overfit_small_batch.py --config configs/e0_centernet.yaml \
  --num-images 20 --epochs 100
```

## 4. Evaluate

Validation is used to select a confidence threshold. Keep that threshold fixed
for the final test evaluation.

```bash
python -m src.evaluate \
  --config configs/e3_full.yaml \
  --checkpoint results/e3_full/best.pt \
  --split val --search-threshold

python -m src.evaluate \
  --config configs/e3_full.yaml \
  --checkpoint results/e3_full/best.pt \
  --split test --threshold 0.25
```

Reported metrics are kept separate:

- RSNA-style score: image-wise `TP/(TP+FP+FN)`, averaged across IoU 0.40–0.75.
- AP50 and AP50:95: one-class detection AP with greedy matching.
- Image ROC-AUC/F1: image score is the maximum predicted box score.
- Detection recall and F1: use the stated confidence and IoU thresholds.

## 5. Demo and benchmark

```bash
streamlit run demo/app.py -- \
  --config configs/e3_full.yaml \
  --checkpoint results/e3_full/best.pt

python scripts/benchmark_speed.py \
  --config configs/e3_full.yaml --batch-size 1
```

Create a failure-case table and overlays (GT green, prediction red):

```bash
python scripts/analyze_failures.py \
  --annotations data/splits.csv \
  --images-dir data/raw/stage_2_train_images \
  --predictions results/e3_full/evaluation_test/predictions.csv \
  --split test --threshold 0.25
```

The demo uses the real checkpoint, draws boxes in original-image coordinates,
and labels the result as research use only.

## Project layout

```text
configs/       E0–E3 ablation configurations
data/          dataset instructions and generated split CSV
src/           data, model, loss, decode, metrics, train, evaluate
scripts/       audit, split, sanity overfit, speed benchmark, ablations
demo/          Streamlit application
results/       generated metrics and checkpoints
```

This is research software for a course project. Its output is not a clinical
diagnosis and must not replace review by a qualified clinician.

## End-to-end notebook

Open `CL_CenterNet_Lite_End_to_End.ipynb`, update the dataset paths in the first
configuration cell, then enable individual stages or set `RUN_ALL = True` to run
the complete audit, split, training, evaluation, benchmark, failure-analysis,
and demo pipeline.

