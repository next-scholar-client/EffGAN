import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
DEMO_SCRIPT = ROOT / "demo" / "train_quick_gan.py"
STYLEGAN_RUNNER = ROOT / "trainers" / "run_stylegan2ada.py"
FASTGAN_RUNNER = ROOT / "trainers" / "run_fastgan.py"
UI_SUMMARY = ROOT / "ui" / "public" / "latest_demo.json"
UI_DATASET_ROOT = ROOT / "data" / "ui_dataset"

app = FastAPI(title="EffGAN Demo API", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DemoRequest(BaseModel):
    trainer: str = Field(default="quick", description="quick | stylegan2ada | fastgan")
    batch_size: int = Field(default=64, ge=8, le=512)
    z_dim: int = Field(default=128, ge=16, le=1024)
    lr: float = Field(default=2e-4, gt=0, le=1e-2)
    max_minutes: float = Field(default=0.1, ge=0.01, le=60)
    dataset_size: int = Field(default=1024, ge=128, le=60000)
    outdir: str = Field(default="artifacts")
    dataset_path: str | None = Field(default=None, description="Optional ImageFolder path.")

    # GitHub-aligned trainer knobs
    dry_run: bool = Field(default=True)
    stylegan_kimg: int = Field(default=200, ge=1, le=25000)
    stylegan_batch: int = Field(default=16, ge=1, le=128)
    fastgan_iter: int = Field(default=20000, ge=100, le=2_000_000)
    fastgan_im_size: int = Field(default=256, ge=64, le=1024)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/dataset/upload")
def upload_dataset_images(
    files: list[UploadFile] = File(...),
    class_name: str = Form(default="class0"),
) -> dict:
    safe_class = class_name.strip().replace("/", "_") or "class0"
    target_dir = UI_DATASET_ROOT / safe_class
    target_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for file in files:
        suffix = Path(file.filename or "image.png").suffix or ".png"
        out = target_dir / f"{uuid.uuid4().hex}{suffix}"
        with out.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        written += 1

    return {
        "dataset_path": str(UI_DATASET_ROOT),
        "class_name": safe_class,
        "uploaded": written,
    }


def ensure_dataset_path(path: str | None) -> None:
    if not path:
        return
    if not Path(path).exists():
        raise HTTPException(status_code=400, detail=f"dataset_path does not exist: {path}")


def run_cmd(cmd: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


@app.post("/run-demo")
def run_demo(req: DemoRequest) -> dict:
    trainer = req.trainer.lower().strip()
    ensure_dataset_path(req.dataset_path)

    if trainer == "quick":
        cmd = [
            sys.executable,
            str(DEMO_SCRIPT),
            "--batch-size",
            str(req.batch_size),
            "--z-dim",
            str(req.z_dim),
            "--lr",
            str(req.lr),
            "--max-minutes",
            str(req.max_minutes),
            "--dataset-size",
            str(req.dataset_size),
            "--outdir",
            req.outdir,
            "--output-json",
            str(UI_SUMMARY),
        ]

        if req.dataset_path:
            cmd.extend(["--dataset-path", req.dataset_path])

    elif trainer == "stylegan2ada":
        if not req.dataset_path:
            raise HTTPException(status_code=400, detail="dataset_path is required for stylegan2ada")
        cmd = [
            sys.executable,
            str(STYLEGAN_RUNNER),
            "--dataset-path",
            req.dataset_path,
            "--outdir",
            str(Path(req.outdir) / "stylegan2ada"),
            "--batch",
            str(req.stylegan_batch),
            "--kimg",
            str(req.stylegan_kimg),
            "--output-json",
            str(UI_SUMMARY),
        ]
        if req.dry_run:
            cmd.append("--dry-run")

    elif trainer == "fastgan":
        if not req.dataset_path:
            raise HTTPException(status_code=400, detail="dataset_path is required for fastgan")
        cmd = [
            sys.executable,
            str(FASTGAN_RUNNER),
            "--dataset-path",
            req.dataset_path,
            "--outdir",
            str(Path(req.outdir) / "fastgan"),
            "--iter",
            str(req.fastgan_iter),
            "--batch-size",
            str(req.batch_size),
            "--im-size",
            str(req.fastgan_im_size),
            "--output-json",
            str(UI_SUMMARY),
        ]
        if req.dry_run:
            cmd.append("--dry-run")
    else:
        raise HTTPException(status_code=400, detail=f"Unknown trainer '{req.trainer}'")

    rc, out, err = run_cmd(cmd)
    if rc != 0:
        raise HTTPException(status_code=500, detail={"stderr": err[-4000:], "stdout": out[-4000:], "cmd": " ".join(cmd)})

    if not UI_SUMMARY.exists():
        raise HTTPException(status_code=500, detail="Run finished but no summary JSON was produced.")

    with UI_SUMMARY.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    return {
        "command": " ".join(cmd),
        "stdout_tail": out[-2000:],
        "summary": summary,
    }
