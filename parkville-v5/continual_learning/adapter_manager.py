"""Adapter lineage + checkpoint registry.

Manifests live in models/adapters/manifest.json. Stable adapter is the
last promoted candidate; candidates never overwrite it.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

MANIFEST = "manifest.json"


class AdapterManager:
    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.stable_dir = self.root / "stable"
        self.cand_dir = self.root / "candidates"
        self.stable_dir.mkdir(exist_ok=True)
        self.cand_dir.mkdir(exist_ok=True)
        self.manifest_path = self.root / MANIFEST
        self.manifests = self._load()

    def _load(self) -> list[dict]:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return []

    def _save(self):
        self.manifest_path.write_text(
            json.dumps(self.manifests, indent=2, ensure_ascii=False),
            encoding="utf-8")

    def register_candidate(self, version: str, adapter_dir: str,
                           base_model: str, parent: str,
                           dataset_manifest: str, config: dict,
                           replay_samples: int = 0) -> dict:
        entry = {
            "version": version,
            "adapter": str(adapter_dir),
            "base_model": base_model,
            "parent": parent,
            "dataset_manifest": dataset_manifest,
            "config": config,
            "replay_samples": replay_samples,
            "eval_report": "",
            "status": "candidate",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self.manifests.append(entry)
        self._save()
        return entry

    def stable_version(self) -> dict | None:
        st = [m for m in self.manifests if m["status"] == "stable"]
        return st[-1] if st else None

    def promote(self, version: str, eval_report: str):
        """Mark candidate stable and record eval report. Caller must have
        already verified thresholds."""
        for m in self.manifests:
            if m["version"] == version and m["status"] == "candidate":
                # demote previous stable
                for p in self.manifests:
                    if p["status"] == "stable":
                        p["status"] = "superseded"
                m["status"] = "stable"
                m["eval_report"] = eval_report
                m["promoted_at"] = datetime.now(timezone.utc).isoformat(
                    timespec="seconds")
                self._save()
                return m
        raise KeyError(f"no candidate named {version}")

    def reject(self, version: str, reason: str):
        for m in self.manifests:
            if m["version"] == version and m["status"] == "candidate":
                m["status"] = "rejected"
                m["reject_reason"] = reason
                self._save()
                return m
        raise KeyError(f"no candidate named {version}")

    def lineage(self, version: str) -> list[str]:
        """Walk parent chain back to base."""
        chain, cur = [], version
        by_ver = {m["version"]: m for m in self.manifests}
        while cur and cur in by_ver:
            chain.append(cur)
            cur = by_ver[cur].get("parent") or ""
        return list(reversed(chain))
