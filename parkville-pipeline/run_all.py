"""Run the full pipeline: scrape -> build dataset -> train -> verify.

Usage: python run_all.py [--skip-scrape] [--skip-train]
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def step(name, script, args=None):
    print(f"\n{'='*60}\n{name}\n{'='*60}")
    cmd = [sys.executable, str(HERE / script)] + (args or [])
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        print(f"FAILED: {name} (exit {r.returncode})")
        sys.exit(r.returncode)
    print(f"OK: {name}")


def main():
    skip_scrape = "--skip-scrape" in sys.argv
    skip_train = "--skip-train" in sys.argv

    if not skip_scrape:
        step("STEP 1/4 scrape", "scrape.py")
    step("STEP 2/4 build dataset", "build_dataset.py")
    if not skip_train:
        step("STEP 3/4 train (fresh LoRA, ~1-1.5h on CPU)", "train.py")
    step("STEP 4/4 verify", "verify.py")
    print("\nPIPELINE COMPLETE")


if __name__ == "__main__":
    main()
