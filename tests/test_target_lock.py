"""Target-lock correctness tests.

Bug D — a target selected by *identity* (name) must never be re-bound to a
different person by the appearance-only ReID recovery path. ReID may hold/refresh
the current track, but re-acquiring a *named* target requires a face-identity
match, not body appearance — otherwise the camera drifts onto the next
visually-similar person, then the next unknown track.
"""

from __future__ import annotations

import numpy as np

from autoptz.config.models import CameraConfig, SourceConfig, TrackingConfig
from autoptz.engine.runtime.messages import BBox, TrackInfo


def _worker(identity_id: str | None = None):
    from autoptz.engine.camera_worker import CameraWorker

    cfg = CameraConfig(
        id="cam-lock-00000001",
        name="t",
        source=SourceConfig(type="usb", address="usb://0"),
        tracking=TrackingConfig(tracking_mode="stable"),
    )
    w = CameraWorker("cam-lock-00000001", cfg, on_telemetry=lambda m: None)
    w._target_identity_id = identity_id
    return w


class TestReidRebindIdentityGate:
    def test_named_target_allows_rebind_only_to_same_identity(self):
        w = _worker(identity_id="A")
        w._track_identity = {5: ("A", "Alice", 0.9), 7: ("B", "Bob", 0.8)}
        assert w._reid_rebind_allows(5) is True  # same identity → allowed
        assert w._reid_rebind_allows(7) is False  # different known person → blocked

    def test_named_target_blocks_rebind_to_unknown_track(self):
        w = _worker(identity_id="A")
        w._track_identity = {}
        # Unknown track (no confirmed identity) → blocked; wait for a face match.
        assert w._reid_rebind_allows(9) is False

    def test_manual_target_allows_appearance_rebind(self):
        w = _worker(identity_id=None)
        w._track_identity = {7: ("B", "Bob", 0.8)}
        # No identity target (clicked/manual): appearance re-bind is the intended behaviour.
        assert w._reid_rebind_allows(7) is True
        assert w._reid_rebind_allows(9) is True


class TestTargetBoxCollapsed:
    """Bug C — a target box that suddenly collapses (occlusion → only legs/partial
    visible) must be flagged so the camera coasts instead of chasing the shrinking
    box down to the last-known partial position. A gradual shrink (the subject
    walking away) must NOT be flagged."""

    def test_first_call_sets_reference_not_collapsed(self):
        w = _worker()
        assert w._target_box_collapsed(0.5) is False
        assert w._target_h_ref == 0.5

    def test_gradual_shrink_not_flagged_and_tracks_reference(self):
        w = _worker()
        w._target_box_collapsed(0.5)
        for h in (0.47, 0.44, 0.41, 0.38):
            assert w._target_box_collapsed(h) is False
        # The healthy-height reference followed the gradual change downward.
        assert w._target_h_ref < 0.5

    def test_sudden_collapse_is_flagged_and_recovers(self):
        w = _worker()
        w._target_box_collapsed(0.5)
        assert w._target_box_collapsed(0.2) is True  # sudden drop below the reference
        # Reference is left intact on collapse, so the subject reappearing at full
        # size is immediately trusted again.
        assert w._target_box_collapsed(0.5) is False


def _track(track_id: int, bbox: BBox, *, confidence: float = 0.9) -> TrackInfo:
    return TrackInfo(track_id=track_id, bbox=bbox, confidence=confidence)


class TestTargetCrossingLock:
    def test_repeated_bbox_jump_stays_held_while_another_person_overlaps(self):
        w = _worker()
        w._target_track_id = 1

        original = _track(1, BBox(x1=100, y1=100, x2=220, y2=360))
        nearby = _track(2, BBox(x1=210, y1=100, x2=330, y2=360))
        w._apply_target_lock([original, nearby], frame=None, now=1.0)
        assert w._target_lock.status == "locked"

        # The selected track suddenly appears on top of the nearby person.
        jumped = _track(1, BBox(x1=300, y1=100, x2=420, y2=360))
        crossing = _track(2, BBox(x1=310, y1=100, x2=430, y2=360))
        w._apply_target_lock([jumped, crossing], frame=None, now=1.1)
        assert w._target_lock.status == "ambiguous"
        assert jumped.lost is True
        assert jumped.bbox.x1 == 100

        # Even a second stable detection at the new position must not release
        # the lock while the competing person still overlaps it.
        repeated = _track(1, BBox(x1=305, y1=100, x2=425, y2=360))
        still_crossing = _track(2, BBox(x1=315, y1=100, x2=435, y2=360))
        w._apply_target_lock([repeated, still_crossing], frame=None, now=1.2)
        assert w._target_lock.status == "ambiguous"
        assert w._target_lock.reason == "blocked"
        assert repeated.lost is True
        assert repeated.bbox.x1 == 100

    def test_repeated_bbox_jump_can_release_after_crowding_clears(self):
        w = _worker()
        w._target_track_id = 1

        original = _track(1, BBox(x1=100, y1=100, x2=220, y2=360))
        nearby = _track(2, BBox(x1=210, y1=100, x2=330, y2=360))
        w._apply_target_lock([original, nearby], frame=None, now=1.0)

        jumped = _track(1, BBox(x1=300, y1=100, x2=420, y2=360))
        crossing = _track(2, BBox(x1=310, y1=100, x2=430, y2=360))
        w._apply_target_lock([jumped, crossing], frame=None, now=1.1)
        assert w._target_lock.status == "ambiguous"

        # Once the competing person is no longer close, two consistent frames
        # are sufficient to confirm that the selected subject really moved.
        clear = _track(2, BBox(x1=500, y1=100, x2=620, y2=360))
        first_clear = _track(1, BBox(x1=300, y1=100, x2=420, y2=360))
        w._apply_target_lock([first_clear, clear], frame=None, now=1.2)
        assert w._target_lock.status == "ambiguous"

        second_clear = _track(1, BBox(x1=305, y1=100, x2=425, y2=360))
        clear_again = _track(2, BBox(x1=500, y1=100, x2=620, y2=360))
        w._apply_target_lock([second_clear, clear_again], frame=None, now=1.3)
        assert w._target_lock.status == "locked"
        assert w._target_lock.trusted_bbox is not None
        assert w._target_lock.trusted_bbox.x1 == 305


class TestTargetBoxEvidence:
    def test_unusable_ptz_box_rejects_degenerate_and_tiny_boxes(self):
        w = _worker()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        assert (
            w._target_box_usable_for_ptz(_track(1, BBox(x1=10, y1=10, x2=10, y2=20)), frame)
            is False
        )
        assert (
            w._target_box_usable_for_ptz(_track(1, BBox(x1=10, y1=10, x2=20, y2=20)), frame)
            is False
        )
        assert (
            w._target_box_usable_for_ptz(_track(1, BBox(x1=10, y1=10, x2=120, y2=140)), frame)
            is True
        )

    def test_unusable_box_never_becomes_initial_trusted_target(self):
        w = _worker()
        w._target_track_id = 1
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        tiny = _track(1, BBox(x1=10, y1=10, x2=20, y2=20))
        w._apply_target_lock([tiny], frame=frame, now=1.0)

        assert tiny.lost is True
        assert w._target_lock.status == "pending"
        assert w._target_lock.reason == "bbox_unusable"
        assert w._target_lock.trusted_bbox is None

    def test_unusable_box_preserves_existing_trusted_target(self):
        w = _worker()
        w._target_track_id = 1
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        first = _track(1, BBox(x1=100, y1=100, x2=220, y2=360))
        w._apply_target_lock([first], frame=frame, now=1.0)

        tiny = _track(1, BBox(x1=500, y1=20, x2=510, y2=30))
        w._apply_target_lock([tiny], frame=frame, now=1.1)

        assert tiny.lost is True
        assert tiny.bbox.x1 == 100
        assert tiny.aim_source != "bbox"
        assert w._target_lock.status == "ambiguous"
        assert w._target_lock.reason == "bbox_unusable"
        assert w._target_lock.trusted_bbox is not None
        assert w._target_lock.trusted_bbox.x1 == 100

    def test_single_bbox_teleport_is_held_until_confirmed(self):
        w = _worker()
        w._target_track_id = 1
        first = _track(1, BBox(x1=100, y1=100, x2=200, y2=320))
        w._apply_target_lock([first], frame=None, now=1.0)
        assert w._target_lock.status == "locked"

        jump = _track(1, BBox(x1=500, y1=100, x2=600, y2=320))
        w._apply_target_lock([jump], frame=None, now=1.1)
        assert w._target_lock.status == "ambiguous"
        assert w._target_lock.reason == "bbox_jump"
        assert jump.lost is True
        assert jump.bbox.x1 == 100

        confirmed = _track(1, BBox(x1=505, y1=102, x2=605, y2=322))
        w._apply_target_lock([confirmed], frame=None, now=1.2)
        assert w._target_lock.status == "locked"
        assert w._target_lock.trusted_bbox is not None
        assert w._target_lock.trusted_bbox.x1 == 505


class TestReidRecoveryDuringAmbiguousHold:
    def test_lost_target_can_be_recovered_by_appearance_while_ambiguous(self):
        from types import SimpleNamespace

        w = _worker()
        w._target_track_id = 1
        w._target_lock.status = "ambiguous"
        w._target_identity_id = None
        w._last_reid_t = 0.0
        w._effective_reid_interval = lambda: 0.25

        class FakeReID:
            available = True
            locked = True

            def __init__(self):
                self.updated = 0

            def embed(self, boxes, frame):
                return np.asarray([[1.0, 0.0]], dtype=np.float32)

            def recover(self, candidates, *, threshold=None, update=True):
                if update:
                    self.updated += 1
                return SimpleNamespace(
                    matched=True,
                    best_score=0.93,
                    best_index=0,
                    scores=[0.93],
                )

        reid = FakeReID()
        w._ensure_reid = lambda: reid
        committed = []
        w._commit_target_track = lambda track_id, **kwargs: committed.append(track_id)

        candidate = _track(2, BBox(x1=300, y1=80, x2=430, y2=370))
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Stable mode requires three consistent appearances before rebinding.
        for now in (10.0, 10.3, 10.6):
            w._maybe_reid_recover([candidate], frame, now)

        assert committed == [2]
        assert reid.updated == 1

    def test_ambiguous_visible_target_does_not_refresh_untrusted_template(self):
        w = _worker()
        w._target_track_id = 1
        w._target_lock.status = "ambiguous"
        w._last_reid_t = 0.0
        w._effective_reid_interval = lambda: 0.25

        class FakeReID:
            available = True
            locked = True

            def __init__(self):
                self.embedded = 0
                self.updated = 0

            def embed(self, boxes, frame):
                self.embedded += 1
                return np.asarray([[1.0, 0.0]], dtype=np.float32)

            def update_target(self, embedding):
                self.updated += 1

        reid = FakeReID()
        w._ensure_reid = lambda: reid
        target = _track(1, BBox(x1=300, y1=80, x2=430, y2=370))
        w._maybe_reid_recover(
            [target],
            np.zeros((480, 640, 3), dtype=np.uint8),
            10.0,
        )

        assert reid.embedded == 0
        assert reid.updated == 0
