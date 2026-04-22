import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

STYLEGAN_REPO = "https://github.com/NVlabs/stylegan2-ada-pytorch.git"


def run(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)


def main():
    p = argparse.ArgumentParser(description="GitHub-aligned StyleGAN2-ADA runner")
    p.add_argument("--dataset-path", required=True)
    p.add_argument("--outdir", default="artifacts/stylegan2ada")
    p.add_argument("--repo-dir", default="external/stylegan2-ada-pytorch")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--kimg", type=int, default=200)
    p.add_argument("--snap", type=int, default=20)
    p.add_argument("--output-json", required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    repo_dir = Path(args.repo_dir)
    repo_dir.parent.mkdir(parents=True, exist_ok=True)

    clone_cmd = ["git", "clone", STYLEGAN_REPO, str(repo_dir)]
    if not repo_dir.exists() and not args.dry_run:
        clone_result = run(clone_cmd)
        if clone_result.returncode != 0:
            raise SystemExit(f"Clone failed: {clone_result.stderr}")

    data_zip = Path(args.outdir) / "dataset.zip"
    data_zip.parent.mkdir(parents=True, exist_ok=True)

    dataset_tool = [
        sys.executable,
        str(repo_dir / "dataset_tool.py"),
        "--source",
        args.dataset_path,
        "--dest",
        str(data_zip),
    ]

    train_cmd = [
        sys.executable,
        str(repo_dir / "train.py"),
        "--outdir",
        args.outdir,
        "--data",
        str(data_zip),
        "--gpus",
        str(args.gpus),
        "--batch",
        str(args.batch),
        "--kimg",
        str(args.kimg),
        "--snap",
        str(args.snap),
        "--cfg",
        "auto",
        "--aug",
        "ada",
    ]

    summary = {
        "trainer": "stylegan2-ada",
        "dataset_path": args.dataset_path,
        "repo_dir": str(repo_dir),
        "repo_exists": repo_dir.exists(),
        "dataset_tool_cmd": " ".join(dataset_tool),
        "train_cmd": " ".join(train_cmd),
        "dry_run": args.dry_run,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }

    if not args.dry_run:
        ds_res = run(dataset_tool)
        summary["dataset_tool_rc"] = ds_res.returncode
        summary["dataset_tool_stdout_tail"] = ds_res.stdout[-2000:]
        summary["dataset_tool_stderr_tail"] = ds_res.stderr[-2000:]
        if ds_res.returncode != 0:
            summary["status"] = "failed_dataset_tool"
        else:
            tr_res = run(train_cmd)
            summary["train_rc"] = tr_res.returncode
            summary["train_stdout_tail"] = tr_res.stdout[-4000:]
            summary["train_stderr_tail"] = tr_res.stderr[-4000:]
            summary["status"] = "ok" if tr_res.returncode == 0 else "failed_train"
    else:
        summary["status"] = "dry_run_only"

    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
