"""Run the full pipeline: scrape -> build dataset -> train -> verify -> export GGUF.

Usage:
    python run_all.py [--url https://site.com/page] [--skip-scrape] [--skip-train]
                      [--skip-export] [--max-pages 40] [--name parkville-voice]
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def arg_value(flag):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


def step(name, script, args=None):
    print(f"\n{'='*60}\n{name}\n{'='*60}")
    cmd = [sys.executable, str(HERE / script)] + (args or [])
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        print(f"FAILED: {name} (exit {r.returncode})")
        sys.exit(r.returncode)
    print(f"OK: {name}")


def load_config_env():
    """Load config.env if present; existing env vars take precedence."""
    cfg = HERE / "config.env"
    if not cfg.exists():
        return
    for line in cfg.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main():
    load_config_env()
    skip_scrape = "--skip-scrape" in sys.argv
    skip_train = "--skip-train" in sys.argv
    skip_export = "--skip-export" in sys.argv
    url = arg_value("--url") or os.environ.get("SITE_URL")
    name = arg_value("--name") or os.environ.get("MODEL_NAME") or "parkville-voice"
    max_pages = arg_value("--max-pages") or "25"

    scrape_args = []
    if url:
        scrape_args += ["--url", url]
    scrape_args += ["--max-pages", max_pages]

    if not skip_scrape:
        step("STEP 1/6 scrape", "scrape.py", scrape_args)
    step("STEP 2/6 build KB", "build_kb.py")
    step("STEP 3/6 build dataset", "build_dataset.py")
    if not skip_train:
        step("STEP 4/6 train (fresh LoRA, ~1-2h on CPU)", "train.py")
    step("STEP 5/6 verify", "verify.py")
    if not skip_export:
        step("STEP 6/6 export GGUF", "export_model.py", ["--name", name])
    print("\nPIPELINE COMPLETE")


if __name__ == "__main__":
    main()
