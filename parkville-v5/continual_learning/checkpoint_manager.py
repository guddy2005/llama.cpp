"""Checkpoint management: keep last N checkpoints + stable snapshot.
Rollback = point stable manifest entry at an older adapter dir.
"""
import json
import shutil
from pathlib import Path


class CheckpointManager:
    def __init__(self, ckpt_root: str, keep: int = 3):
        self.root = Path(ckpt_root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.keep = keep

    def save(self, name: str, src_dir: str) -> str:
        dst = self.root / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src_dir, dst)
        self._prune()
        return str(dst)

    def list(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def restore(self, name: str, target_dir: str) -> str:
        """Copy a checkpoint back to target_dir (rollback)."""
        src = self.root / name
        if not src.exists():
            raise FileNotFoundError(name)
        target = Path(target_dir)
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(src, target)
        return str(target)

    def _prune(self):
        ckpts = sorted(self.root.iterdir(),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        for p in ckpts[self.keep:]:
            shutil.rmtree(p)
