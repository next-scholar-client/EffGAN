import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

FASTGAN_REPO = "https://github.com/odegeasslbc/FastGAN-pytorch.git"


def run(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)


def main():
    p = argparse.ArgumentParser(description="GitHub-aligned FastGAN runner")
    p.add_argument("--dataset-path", required=True)
    p.add_argument("--outdir", default="artifacts/fastgan")
    p.add_argument("--repo-dir", default="external/FastGAN-pytorch")
    p.add_argument("--iter", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--im-size", type=int, default=256)
    p.add_argument("--output-json", required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    repo_dir = Path(args.repo_dir)
    repo_dir.parent.mkdir(parents=True, exist_ok=True)

    if not repo_dir.exists() and not args.dry_run:
        clone_result = run(["git", "clone", FASTGAN_REPO, str(repo_dir)])
        if clone_result.returncode != 0:
            raise SystemExit(f"Clone failed: {clone_result.stderr}")

    train_cmd = [
        sys.executable,
        "train.py",
        "--path",
        args.dataset_path,
        "--iter",
        str(args.iter),
        "--batch_size",
        str(args.batch_size),
        "--im_size",
        str(args.im_size),
        "--ckpt",
        args.outdir,
    ]

    summary = {
        "trainer": "fastgan",
        "dataset_path": args.dataset_path,
        "repo_dir": str(repo_dir),
        "repo_exists": repo_dir.exists(),
        "train_cmd": " ".join(train_cmd),
        "dry_run": args.dry_run,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }

    if not args.dry_run:
        os.makedirs(args.outdir, exist_ok=True)
        res = run(train_cmd, cwd=repo_dir)
        summary["train_rc"] = res.returncode
        summary["train_stdout_tail"] = res.stdout[-4000:]
        summary["train_stderr_tail"] = res.stderr[-4000:]
        summary["status"] = "ok" if res.returncode == 0 else "failed_train"
    else:
        summary["status"] = "dry_run_only"

    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
