# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for ObservationStore ring buffers and SessionControlManager."""

from __future__ import annotations

import numpy as np

from ruainfer.session import (
    ObservationStore,
    SessionControlManager,
    parse_frame_ref,
    parse_frame_uri_options,
)


def test_observation_store_ring_dedup_and_window() -> None:
    """ObservationStore deduplicates identical frames and slices windows."""
    store = ObservationStore(max_entries_per_session=4)
    img1 = np.full((8, 8, 3), 10, dtype=np.uint8)
    img2 = np.full((8, 8, 3), 20, dtype=np.uint8)

    r1 = store.put("ep1", frames={"front": img1}, seq=1, timestamp_s=1.0)
    r2 = store.put("ep1", frames={"front": img1}, seq=2, timestamp_s=1.2)
    r3 = store.put("ep1", frames={"front": img2}, seq=3, timestamp_s=1.5)

    ref1 = r1["frames"][0]["frame_ref"]
    assert r2["frames"][0]["frame_ref"] == ref1
    assert r2["frames"][0]["deduplicated"] is True
    assert r3["frames"][0]["deduplicated"] is False

    parsed, opts = parse_frame_uri_options(
        f"ruainfer://frame/{ref1}?max_side=384&format=jpeg&quality=75"
    )
    assert parsed == ref1
    assert opts == {"max_side": 384, "image_format": "jpeg", "jpeg_quality": 75}
    assert parse_frame_ref({"frame_ref": ref1}) == ref1
    assert np.array_equal(store.resolve_rgb(ref1), img1)
    assert store.resolve_data_url(f"ruainfer://frame/{ref1}").startswith("data:image/")

    win = store.get_window("ep1", length=2, include_frames=True)
    assert [row["seq"] for row in win] == [2, 3]
    assert np.array_equal(win[1]["rgb_frames"]["front"], img2)

    evicted = store.evict_session("ep1")
    assert evicted == 2
    assert store.get_window("ep1") == []


def test_session_control_stale_drop_and_abort() -> None:
    """SessionControlManager drops older seqs and aborts superseded requests."""
    ctrl = SessionControlManager()
    aborted: list[str] = []

    req1, err1 = ctrl.begin_request(
        session_id="ep1",
        role="observer",
        request_id="r1",
        supersede_group="mid_act",
        seq=5,
        abort_callback=lambda: aborted.append("r1"),
    )
    assert err1 is None and req1 is not None

    req2, err2 = ctrl.begin_request(
        session_id="ep1",
        role="observer",
        request_id="r2",
        supersede_group="mid_act",
        seq=3,
    )
    assert req2 is None and err2 is not None
    assert err2["status"] == "stale_dropped"

    req3, err3 = ctrl.begin_request(
        session_id="ep1",
        role="observer",
        request_id="r3",
        supersede_group="mid_act",
        seq=6,
        abort_callback=lambda: aborted.append("r3"),
    )
    assert err3 is None and req3 is not None
    assert aborted == ["r1"]
    assert req1.cancelled.is_set()

    res = ctrl.abort(session_id="ep1", role="observer")
    assert res["aborted_count"] == 1
    assert aborted == ["r1", "r3"]
