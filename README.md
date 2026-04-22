# EffGAN: Fast GAN Selection + 1-Hour Demo Pipeline

This repo supports three training paths while keeping the React dataset-generation flow:

1. **quick**: local compact GAN demo (`demo/train_quick_gan.py`)
2. **stylegan2ada**: GitHub-aligned wrapper around NVLabs StyleGAN2-ADA (`trainers/run_stylegan2ada.py`)
3. **fastgan**: GitHub-aligned wrapper around FastGAN PyTorch repo (`trainers/run_fastgan.py`)

## Start backend + UI

Terminal 1:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn api.server:app --host 127.0.0.1 --port 8000
```

Terminal 2:
```bash
cd ui
npm install
npm run dev
```

## React dataset generation flow

1. Generate app-flow images (login/inbox/editor/logout) from React.
2. Upload via `POST /dataset/upload`.
3. Dataset is stored in ImageFolder structure at `data/ui_dataset/<class>/`.

## Run trainer via API

`POST /run-demo` accepts `trainer`:
- `quick`
- `stylegan2ada`
- `fastgan`

### Important validation rules

- `dataset_path` is required for `stylegan2ada` and `fastgan`.
- If `dataset_path` is provided, API validates it exists and returns HTTP 400 if not.
- `batch_size >= 8` and `dataset_size >= 128` on API schema.

### Example payload (Quick)

```json
{
  "trainer": "quick",
  "dataset_path": "/workspace/EffGAN/data/ui_dataset",
  "outdir": "artifacts",
  "batch_size": 8,
  "z_dim": 128,
  "lr": 0.0002,
  "max_minutes": 0.1,
  "dataset_size": 1024
}
```

### Example payload (StyleGAN2-ADA dry-run)

```json
{
  "trainer": "stylegan2ada",
  "dataset_path": "/workspace/EffGAN/data/ui_dataset",
  "outdir": "artifacts",
  "dry_run": true,
  "stylegan_kimg": 200,
  "stylegan_batch": 16
}
```

### Example payload (FastGAN dry-run)

```json
{
  "trainer": "fastgan",
  "dataset_path": "/workspace/EffGAN/data/ui_dataset",
  "outdir": "artifacts",
  "dry_run": true,
  "fastgan_iter": 20000,
  "fastgan_im_size": 256,
  "batch_size": 8
}
```

## Notes

- For GitHub-aligned runners:
  - with `dry_run=true`: commands are generated and summarized without cloning/running training.
  - with `dry_run=false`: repos are cloned under `external/` if missing, then training flow executes.
- StyleGAN2-ADA wrapper prepares dataset zip using `dataset_tool.py` when not in dry-run mode.
- Full training can be compute intensive; dry-run mode is the safest first validation step.
