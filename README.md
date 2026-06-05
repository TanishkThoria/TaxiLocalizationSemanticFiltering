# TaxiLocalizationSemanticFiltering

Repo structure
```
.
├── data
│   ├── airport_map
│   ├── dataset
│   │   ├── static_dataset
│   │   │   ├── train
│   │   │   └── validation
│   │   └── trajectories
│   │       ├── test
│   │       └── validation
│   ├── filter_eval
│   └── segmentation_model
├── output
│   ├── figures
│   └── tables
├── README.md
├── scripts
│   ├── 00_airport_map.sh
│   ├── 01_generate_dataset.sh
│   ├── 02_train_segmentation_model.sh
│   ├── 03_precompute_segmentation_masks.sh
│   ├── 04_hyperparameter_optimization.sh
│   ├── 05_filter_eval.sh
│   ├── 06_calibration_recalibration.sh
│   ├── 07_plots_tables.sh
│   └── config.json
└── src
```