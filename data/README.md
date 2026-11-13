# Data

Large datasets are intentionally excluded from Git. A typical local layout is:

```text
data/raw/
  stage_2_train_labels.csv
  stage_2_train_images/
    <patientId>.dcm
data/splits.csv
```

Run `scripts/audit_dataset.py` before training, then generate `splits.csv` with
`scripts/make_splits.py`. The loader also accepts a preprocessed image directory
containing PNG/JPG/TIFF/BMP files.

