# ICAFusion: corrected implementation and valid single-modality baselines

This is a standalone appendix, not the main SPLA / YOLOv11 model. Run its commands
from `study/icafusion_24videos`, in a separate environment.

## Scope and evidence

The implementation includes complete optimizer parameter coverage, query-consistent
bidirectional cross-attention, and identical bilinear interpolation in training and
evaluation. PSF-TDC remains the original zero-gated residual version. No learned
spatial warp or quality gate has been added.

Only the completed **pure RGB** and **pure IR** baselines are published. They do
not execute TransformerFusionBlock and are unaffected by the fusion defects.
Each CSV contains 70 epochs (CSV epoch 0 is after the first training epoch).
The original single-modality architecture and tensor names are preserved.

All old fusion runs, optimizer-only fusion runs, the exploratory IR PSF-TDC run,
mixed historical comparison tables, and fault-reproduction source backups are
excluded. The final corrected-fusion results directory was empty when the whole
authorized workspace was checked on 2026-12-07. Therefore **no completed corrected
fusion results or fusion checkpoints are claimed or included**.

| Valid baseline | Peak val AP50 | Peak val AP50-95 | Last-10 mean val AP50-95 |
| --- | ---: | ---: | ---: |
| RGB | 98.7267% | 50.7282% | 48.9773% |
| IR | 99.2471% | 59.9209% | 58.9580% |

RGB and IR use their own sensor annotations; their localization scores are not a
matched-coordinate fusion comparison. This is a single-seed study. `best` is
selected by AP50, not AP50-95; the CSV maxima need not correspond to saved models.
FP/FN and P/R use each epoch's max-F1 threshold. No independent test-set result is
published here. Full per-epoch records, event files and aggregate plots are under
`results`; weights are tensor-only Safetensors with adjacent JSON metadata.

## Environment and data

Use a separate Python 3.10 environment. `environment-icafusion.yml` records the
tested Windows dependency versions, including PyTorch 2.11.0+cu128. The repository's
main SPLA environment is different. No packages are installed automatically.

```text
conda env create -f environment-icafusion.yml
conda activate icafusion
python scripts/configure_dataset.py --dataset-root /absolute/path/to/anti_uav_24videos
```

Obtain the dataset separately. Expected folders are `visible`, `infrared`,
`labels` (RGB boxes), and `labels_ir`, each with `train`, `val`, and `test`.
See `metadata/split_summary.json`. The preparation utility requires an explicit
original-dataset `--source`; it refuses to overwrite an existing prepared dataset.

Obtain the official YOLOv5s v6.0 COCO checkpoint separately from
https://github.com/ultralytics/yolov5/releases/tag/v6.0 and save it as
`weights/yolov5s-v6.0.pt`. Expected SHA256:
`c3b140f32001a9eec4afa07120b3851eb1b6c2c7c7e7a4303af9eadfacbeb598`.

## Corrected fusion training (commands only; no results yet)

Run these sequentially. Both variants start from the official COCO checkpoint.

```text
python train.py --modality fusion --weights weights/yolov5s-v6.0.pt --yolov5s-pretrained --cfg models/transformer/yolov5s_Transfusion_AntiUAV.yaml --data data/multispectral/anti_uav_24videos.yaml --epochs 70 --batch-size 4 --img-size 640 --device 0 --workers 0 --project runs/train_fusion_routing_fixed --name fusion_baseline
python train.py --modality fusion --weights weights/yolov5s-v6.0.pt --yolov5s-pretrained --cfg models/transformer/yolov5s_Transfusion_AntiUAV_PSFTDC.yaml --data data/multispectral/anti_uav_24videos.yaml --epochs 70 --batch-size 4 --img-size 640 --device 0 --workers 0 --project runs/train_fusion_routing_fixed --name fusion_psftdc
python -m tensorboard.main --logdir runs/train_fusion_routing_fixed --host 127.0.0.1 --port 6008
```

For published baseline curves, use `python -m tensorboard.main --logdir results`.
Training, testing and TensorBoard start only when their commands are run.
Old fusion checkpoints must not be interpreted as corrected-fusion evidence.

## Load published baseline weights

```text
python scripts/load_published_checkpoint.py --weights results/pure_ir/weights/best.safetensors
```

An adjacent JSON records architecture, model configuration, class names, stride,
and the SHA256 of the original local checkpoint. Tensor data are preserved exactly.
For the legacy `test.py` interface, explicitly add `--export-pt weights/local_ir_best.pt`
to create a local trusted checkpoint, then pass that local file to `test.py`.

## Verification

```text
python -m unittest -v scripts.test_fusion_routing scripts.test_optimizer_groups
python scripts/smoke_psftdc.py
```

The smoke test needs the configured dataset and the official checkpoint. It uses
two real samples and two updates per model, not a full training run. CUDA coverage
is reported separately from CPU tests. Publication verification records exact
state-dict equality after checkpoint conversion and the checks run for this upload.
