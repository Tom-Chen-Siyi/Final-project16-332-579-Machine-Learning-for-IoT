## Multimodal Sentiment Analysis (Text + Image)

This repository implements **multimodal sentiment classification** with three-class outputs (**negative / neutral / positive**):
- **Text-only**: sentiment classification from text
- **Image-only**: sentiment classification from images (CNN or ResNet18)
- **Multimodal**: fuse text + image features (early / late / attention fusion) + ablations and comparison scripts

> Note: `data/` and `data/models/` are typically not committed (see `.gitignore`). You need to prepare or generate the required datasets/models locally.

---

## Quickstart

### Environment setup

- **Option A: Conda (recommended)**

```bash
conda env create -f environnement.yml
conda activate ps
```

If the environment already exists:

```bash
conda env update -n ps -f environnement.yml
conda activate ps
```

- **Option B: pip (minimal)**

```bash
pip install -r requirements.txt
```

### Required local files (data & models)

Training/evaluation expects these files (relative to repo root):

- **Word2Vec model**: `data/models/WORD2VEC.model`

- **Processed CSVs (common)**:
  - `data/processed/text.csv` (text samples)
  - `data/processed/train_images.csv`, `val_images.csv`, `test_images.csv` (image splits)
  - `data/processed/multimodal.csv` (multimodal samples)
  - `data/processed/multimodal_test.csv` (multimodal test split used by evaluation scripts)

- **B-T4SA official split lists (optional, recommended)**:
  - `data/processed/b-t4sa_train.txt`
  - `data/processed/b-t4sa_val.txt`
  - `data/processed/b-t4sa_test.txt`
  - `data/processed/b-t4sa_all.txt`

`src/train/train_image_model.py` and `src/train/train_text_model.py` will try to build train/val/test CSVs from the official split files when they exist.

---

## Training

### Train the text model (Text-only)

```bash
python src/train/train_text_model.py
```

Key files:
- **Dataset**: `src/dataset_generators/text_dataset.py` (reads `data/processed/text.csv` and converts tokens to Word2Vec indices)
- **Model**: `src/models/text_model.py` (Embedding + Dropout + BiLSTM (optional) + classifier)
- **Training loop**: `src/utils/utils.py` (`train()` / `train_epoch()` / `val()` / `test()`)

Text ablations (environment variables):
- `TEXT_RANDOM_EMBED=1`: random embedding initialization
- `TEXT_FREEZE_EMBED=0`: do not freeze pretrained embeddings
- `TEXT_REMOVE_LSTM=1`: remove LSTM and use mean pooling instead

### Train the image model (Image-only)

```bash
python src/train/train_image_model.py
```

Optional environment variables:
- `IMAGE_BACKBONE=cnn|resnet18`
- `IMAGE_PRETRAINED=1` (ResNet18 only, load ImageNet weights)
- `IMG_BATCH=...` `IMG_LR=...` `IMG_EPOCHS=...`

Key files:
- **Dataset**: `src/dataset_generators/image_dataset.py` (reads `train_images.csv` / `val_images.csv` / `test_images.csv`)
- **CNN model**: `src/models/image_model.py`
- **ResNet18 model**: `src/models/image_resnet.py`

### Train the multimodal model (Text + Image)

```bash
python src/train/train_multi_modal_model.py
```

Fusion selection (environment variables):
- `FUSION_TYPE=attention|early|late` (default: `attention`)
- `IMG_BACKBONE=cnn|resnet18` (default: `cnn`)
- `MODEL_NAME=...` (used for checkpoint and metric filenames)
- `LR=...` `WEIGHT_DECAY=...` `MULTI_BATCH=...` `MULTI_EPOCHS=...`

Key files:
- **Dataset**: `src/dataset_generators/multi_modal_dataset.py` (reads `data/processed/multimodal.csv`)
- **Baseline fusion**: `src/models/multi_modal_model.py` (concat image/text features → MLP → classifier)
- **Fusion variants**:
  - `src/models/fusion_variants.py`: EarlyFusion / LateFusion
  - `src/models/multi_modal_attention.py`: AttentionMultimodalModel (optionally supports LoRA adapters)

---

## Evaluation / Ablations

### Compare fusion strategies (early / late / attention)

```bash
python scripts/eval_fusion_variants.py
```

- Evaluates fusion variants on `data/processed/multimodal_test.csv` and writes classification reports + confusion matrices.
- Default checkpoints (evaluated if present):
  - `data/models/MULTI_attention.pt`
  - `data/models/MULTI_late_a05.pt`
  - `data/models/MULTI_early.pt`

### Multimodal ablation (both / text-only / image-only)

```bash
python scripts/eval_mm_ablation.py
```

- Loads a trained multimodal checkpoint (default: `data/models/MULTIMODAL_MODEL.pt`) and evaluates by zeroing out one modality.

---

## Outputs

- **Checkpoints**: saved to `data/models/<MODEL_NAME>.<ext>`
  - save logic: `src/utils/utils.py::save_model()`
  - extension controlled by `MODEL_EXT` (default: `pt`)

- **Training metrics CSV**: `metrics/<MODEL_NAME>.csv`
- **Plots / confusion matrices**: `src/images/`
- **Logs**: `logs/` (typically your redirected training outputs)

---

## Project structure (what each folder/file does)

### Repo root

- `README.md`: project documentation
- `environnement.yml`: Conda environment (includes PyTorch/CUDA and other full dependencies)
- `requirements.txt`: pip dependencies (minimal)
- `main.py`: experimental inference/API entry (includes single-modality and multimodal prediction examples + a Flask API draft; you may need to adjust paths/models locally)
- `Confusion matrix.py`: standalone confusion-matrix plotting script (manually filled matrix)

### `src/`

- **`src/models/` (model definitions)**
  - `__init__.py`: exports `TextModel`, `ImageModel`, `MultimodalModel`, fusion variants, etc.
  - `text_model.py`: text encoder/classifier (Word2Vec embedding + optional BiLSTM)
  - `image_model.py`: CNN image classifier / feature extractor
  - `image_resnet.py`: ResNet18 backbone classifier / feature extractor
  - `multi_modal_model.py`: baseline multimodal fusion (concat features)
  - `fusion_variants.py`: EarlyFusion / LateFusion
  - `multi_modal_attention.py`: attention-based fusion (+ optional LoRA)

- **`src/dataset_generators/` (datasets)**
  - `image_dataset.py`: image dataset from CSV → `(image_tensor, label)`
  - `text_dataset.py`: text dataset from CSV → `(token_index_tensor, label)`
  - `multi_modal_dataset.py`: multimodal dataset from CSV → `(token_index_tensor, image_tensor, label)`; supports `MULTI_LIMIT`, `MULTI_DROP_TEXT`, `MULTI_DROP_IMAGE` for speed/ablation
  - `__init__.py`: dataset exports
  - `multi_modal_model.py`: appears to be an unfinished/legacy file (safe to ignore if unused)

- **`src/train/` (training scripts)**
  - `train_text_model.py`: train text-only model (+ report/confusion matrix)
  - `train_image_model.py`: train image-only model (+ report/confusion matrix)
  - `train_multi_modal_model.py`: train multimodal model (fusion/backbone configurable)

- **`src/eval/` (legacy/backup evaluation scripts)**
  - `eval_multimodal_ablation.py`: older multimodal ablation script (overlaps with `scripts/`)

- **`src/utils/` (training/inference utilities)**
  - `utils.py`: training/validation/testing loops, checkpoint saving, text cleaning, and `predict()` helper

- **`src/images/` (generated figures)**
  - accuracy curves, confusion matrices, etc.

### `scripts/` (evaluation & comparison)

- `eval_fusion_variants.py`: compare fusion strategies
- `eval_mm_ablation.py`: multimodal ablation (both / text-only / image-only)

### `notebooks/` (experiments)

- `text_model.ipynb`: text model experiments
- `images_model.ipynb`: image model experiments
- `multi_modal_model.ipynb`: multimodal model experiments

---

## FAQ

- **Why are CSVs/checkpoints missing in the repo?**
  - By default `.gitignore` ignores `data/processed/*.csv` and `data/models/*`. Generate/download them locally.

- **Why are some paths hard-coded?**
  - Some scripts are experimental/legacy. For training/evaluation, prefer `src/train/` and `scripts/` and keep your local `data/processed/` + `data/models/` aligned with the paths documented above.
