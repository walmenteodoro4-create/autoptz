"""ReID device auto-selection.

OSNet ReID was pinned to ``device="cpu"`` — a major per-frame cost on Macs that
also stalled the inference thread via the GIL. It should prefer the platform GPU
(Apple ``mps`` / CUDA) and fall back to CPU, so the appearance pass gets off the
CPU where possible.
"""

from __future__ import annotations

from pathlib import Path

import autoptz.engine.pipeline.reid as reid_module
from autoptz.engine.pipeline.reid import BodyReID, _best_reid_device, _pick_device


class TestPickDevice:
    def test_prefers_mps(self):
        assert _pick_device(has_mps=True, has_cuda=False) == "mps"

    def test_prefers_cuda_when_no_mps(self):
        assert _pick_device(has_mps=False, has_cuda=True) == "cuda"

    def test_mps_wins_over_cuda(self):
        assert _pick_device(has_mps=True, has_cuda=True) == "mps"

    def test_cpu_when_nothing(self):
        assert _pick_device(has_mps=False, has_cuda=False) == "cpu"


class TestBestReidDevice:
    def test_returns_a_valid_device(self):
        assert _best_reid_device() in {"mps", "cuda", "cpu"}

    def test_env_override_forces_device(self, monkeypatch):
        monkeypatch.setenv("AUTOPTZ_REID_DEVICE", "cpu")
        assert _best_reid_device() == "cpu"

    def test_env_override_ignores_garbage(self, monkeypatch):
        monkeypatch.setenv("AUTOPTZ_REID_DEVICE", "banana")
        assert _best_reid_device() in {"mps", "cuda", "cpu"}



class TestBundledWeights:
    def test_bundled_path_points_to_package_models(self):
        path = reid_module._bundled_osnet_path()
        assert path.name == "osnet_x0_25_msmt17.pt"
        assert path.parent.name == "models"
        assert path.parent.parent.name == "autoptz"

    def test_frozen_app_does_not_fall_back_to_network_download(self, monkeypatch, tmp_path):
        missing = tmp_path / "missing" / "osnet_x0_25_msmt17.pt"
        monkeypatch.setattr(reid_module, "_bundled_osnet_path", lambda: missing)
        monkeypatch.setattr(reid_module.sys, "frozen", True, raising=False)

        body_reid = BodyReID(device="cpu")

        assert body_reid.available is False
