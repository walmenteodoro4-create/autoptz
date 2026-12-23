"""CLI to pre-fetch / export AutoPTZ models offline.

Run once on a machine *with* network + the ML stack so the app starts with
detection working even when later run offline:

    python -m tools.fetch_models                # default cache dir
    python -m tools.fetch_models --cache-dir /tmp/m
    python -m tools.fetch_models --remove       # delete AutoPTZ-managed models

It downloads/exports detector tiers, pose, and OSNet ReID into the platform
app-data ``…/AutoPTZ/models`` dir (the same dir
:class:`autoptz.engine.runtime.models.ModelManager` reads at engine start), and
pre-downloads the face-recognition pack (insightface ``buffalo_l``) into the
insightface cache so face enrolment works when later run OFFLINE — the fix for
"faces never save on an offline first-run".  Skip the face step with
``--detector-only``. The OSNet ReID checkpoint is downloaded into the same
model directory and CPU-load-tested before this command reports success.

Exit code 0 only when at least one detector ONNX and the OSNet ReID checkpoint
are available and OSNet loads successfully. Pose and face models are optional.
A failed face download is a warning only, not a hard failure.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys


OSNET_FILENAME = "osnet_x0_25_msmt17.pt"
OSNET_GOOGLE_DRIVE_ID = "1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF"
OSNET_MIN_BYTES = 1_000_000


def ensure_reid_model(cache_dir: Path, log: logging.Logger) -> bool:
    """Download and CPU-load-test OSNet so packaged builds work fully offline."""
    destination = cache_dir / OSNET_FILENAME
    destination.parent.mkdir(parents=True, exist_ok=True)

    if not destination.is_file() or destination.stat().st_size < OSNET_MIN_BYTES:
        destination.unlink(missing_ok=True)
        try:
            import gdown
        except ImportError:
            log.error("gdown is required to prefetch the OSNet ReID checkpoint.")
            return False
        log.info("Fetching OSNet ReID checkpoint into %s ...", destination)
        downloaded = gdown.download(
            id=OSNET_GOOGLE_DRIVE_ID,
            output=str(destination),
            quiet=False,
        )
        if not downloaded or not destination.is_file():
            log.error("OSNet checkpoint download failed.")
            return False

    if destination.stat().st_size < OSNET_MIN_BYTES:
        log.error("OSNet checkpoint is incomplete or invalid: %s", destination)
        destination.unlink(missing_ok=True)
        return False

    # A file existing on disk is not enough: instantiate the exact runtime
    # backend against the local path so a broken checkpoint/API fails the build.
    try:
        from autoptz.engine.pipeline.reid import BodyReID

        backend = BodyReID(weights=destination, device="cpu")
        if not backend.available:
            log.error("OSNet checkpoint was downloaded but BoxMOT could not load it.")
            return False
        log.info("OSNet checkpoint loaded successfully on CPU: %s", destination)
        return True
    except Exception as exc:  # noqa: BLE001
        log.error("OSNet load validation failed: %s", exc, exc_info=True)
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fetch_models",
        description="Pre-download/export AutoPTZ detector and pose models for offline use.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override the model cache directory (default: platform app-data …/AutoPTZ/models).",
    )
    parser.add_argument(
        "--detector-only",
        action="store_true",
        help="Fetch detector tiers only; skip the pose and face models.",
    )
    parser.add_argument(
        "--remove",
        action="store_true",
        help="Delete AutoPTZ-managed detector/pose model files from the cache.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("fetch_models")

    # Import lazily so --help works without the engine package importable.
    from autoptz.engine.runtime.models import ModelManager

    mgr = ModelManager(cache_dir=args.cache_dir)
    log.info("Model cache dir: %s", mgr.cache_dir)

    if args.remove:
        rows = mgr.remove_app_models()
        if not rows:
            log.info("No AutoPTZ-managed model files found.")
            return 0
        remove_failed = [row for row in rows if row["state"] != "removed"]
        for row in rows:
            if row["state"] == "removed":
                log.info("  → removed: %s", row["path"])
            else:
                log.error("  → FAILED: %s (%s)", row["path"], row["error"])
        return 1 if remove_failed else 0

    failed: list[str] = []
    detector_ok = False
    for row in mgr.ensure_app_models(
        include_pose=not args.detector_only,
        progress=lambda label, value, total: log.info("[%d/%d] %s", value, total, label),
    ):
        if row["state"] == "ok":
            if row.get("key", "").startswith("detector_"):
                detector_ok = True
            log.info("  → ready: %s", row["path"])
        else:
            failed.append(f"{row['name']}: {row['error']}")
            log.error("  → FAILED: %s", row["error"])

    if failed:
        log.error(
            "Some tiers could not be fetched (need `ultralytics` installed + "
            "network access, or set AUTOPTZ_MODEL_URL):\n  - %s",
            "\n  - ".join(failed),
        )

    # ReID is required for identity-preserving recovery after occlusion. Unlike
    # the optional face pack, a missing OSNet checkpoint makes the Windows build
    # incomplete, because first-run internet access is not guaranteed.
    reid_ok = ensure_reid_model(mgr.cache_dir, log)
    if not reid_ok:
        failed.append("OSNet ReID checkpoint: unavailable or failed CPU load test")

    # Face pack (insightface buffalo_l): pre-download so offline runs can enrol
    # faces.  Best-effort — a failure here is a warning, never a hard exit, since
    # face recognition is optional (manual click-to-track still works).
    if not args.detector_only:
        # Delegate to the same ModelManager method the GUI's Manage Models dialog
        # uses, so there is one path that downloads the face pack INTO the app-data
        # cache (…/insightface) — the tree the build scripts pass via
        # --cache-dir autoptz/models, bundled by packaging/autoptz.spec and resolved
        # by insightface_root() at runtime.
        log.info("Fetching face model (insightface buffalo_l) into %s ...", mgr.cache_dir)
        results = mgr.ensure_face_pack()
        if results and results[0].get("state") == "failed":
            log.warning(
                "  → face model NOT available (offline face enrolment will be disabled): %s",
                results[0].get("error", ""),
            )
        else:
            log.info("  → ready: insightface buffalo_l")

    return 0 if detector_ok and reid_ok else 1


if __name__ == "__main__":
    sys.exit(main())
