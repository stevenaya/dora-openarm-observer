# Copyright 2026 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for parallel decoding, canonical qpos, and history selection."""

# ruff: noqa: D103

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import math

import cv2
import numpy as np
import pyarrow as pa
import pytest

import dora_openarm_observer.main as observer
from dora_openarm_observer.main import (
    _ObservationSnapshot,
    _build_output,
    _build_snapshot,
    _qpos,
    _select_history_items,
)


QPOS_TYPE = pa.struct([("qpos", pa.list_(pa.float32()))])


def _camera_event(value, source_timestamp=0):
    image = np.full((2, 3, 3), value, dtype=np.uint8)
    encoded, jpeg = cv2.imencode(".jpg", image)
    assert encoded
    return {
        "value": pa.array(jpeg.reshape(-1), type=pa.uint8()),
        "source_timestamp": source_timestamp,
    }


def _qpos_event(values, source_timestamp=0):
    return {
        "value": pa.array([{"qpos": values}], type=QPOS_TYPE),
        "source_timestamp": source_timestamp,
    }


@pytest.mark.parametrize("arms", [("right", "left"), ("right",)])
@pytest.mark.parametrize("identified", [True, False])
def test_start_waits_for_current_arms_and_fresh_observations(
    monkeypatch, arms, identified
):
    outputs = []

    class Node(list):
        def send_output(self, name, value, metadata):
            outputs.append((value, metadata))

    node = Node()

    def event(name, value=None, metadata=None):
        node.append(
            {"type": "INPUT", "id": name, "value": value, "metadata": metadata or {}}
        )

    def status(side, value, metadata=None):
        event(f"arm_{side}_status", pa.array([value]), metadata)

    def samples(value):
        for side in arms:
            event(f"arm_{side}", _qpos_event([value] * 8)["value"], {"timestamp": value})
        for camera in observer.CAMERA_ORDER:
            if camera == "camera_wrist_left" and "left" not in arms:
                continue
            event(camera, _camera_event(value)["value"], {"timestamp": value})

    for side in arms:
        status(side, "started")  # Startup status must not satisfy the next Start.
    for attempt in range(2):
        identity = {"episode_attempt_id": str(attempt)} if identified else {}
        event("command", pa.array(["start"]), identity)
        samples(1)
        event("tick")
        if identified:
            for side in arms:
                status(side, "stopped")
                status(side, "started", {"episode_attempt_id": "old"})
            samples(2)
            event("tick")
        for side in arms[:-1]:
            status(side, "started", identity)
            samples(3)
            event("tick")
        samples(4)  # Buffered during startup; must not become the first observation.
        status(arms[-1], "started", identity)
        event("tick")
        samples(10 + attempt)
        event("tick")
        for side in arms:
            status(side, "aligned")
        event("tick")  # Alignment status must not restart history/observation IDs.
        event("command", pa.array(["intervene"]))
        samples(20)
        event("tick")

    monkeypatch.setattr(observer.dora, "Node", lambda: node)
    monkeypatch.setenv("OBSERVER", json.dumps({"arms": list(arms)}))
    observer.main()
    assert len(outputs) == 4
    for index, (value, metadata) in enumerate(outputs):
        assert value.field("position").to_pylist() == [
            [10 + index // 2] * (8 * len(arms))
        ]
        assert value.field("id").to_pylist() == [index % 2]
        assert metadata.get("episode_attempt_id") == (
            str(index // 2) if identified else None
        )


def test_parallel_decode_preserves_mainline_output_format():
    observation = {
        "arm_right": _qpos_event([1.0, 2.0]),
        "arm_left": _qpos_event([3.0, 4.0]),
        "camera_wrist_right": _camera_event(10),
        "camera_wrist_left": _camera_event(20),
        "camera_head_left": _camera_event(30),
        "camera_head_right": _camera_event(40),
        "camera_ceiling": _camera_event(50, source_timestamp=5),
        "id": 7,
    }
    metadata = {}

    with ThreadPoolExecutor(max_workers=3) as decode_pool:
        snapshot = _build_snapshot(observation, None, "pick", decode_pool)
    output = _build_output([snapshot], metadata)

    assert output.type.names == [
        "position",
        "camera_wrist_right",
        "camera_wrist_left",
        "camera_head_left",
        "camera_head_right",
        "camera_ceiling",
        "phase_classifier_result",
        "task_prompt",
        "id",
    ]
    assert output.field("position").to_pylist() == [[1.0, 2.0, 3.0, 4.0]]
    assert output.field("position").type == pa.list_(pa.float32())
    assert output.field("camera_ceiling").type == pa.list_(pa.uint8())
    assert output.field("task_prompt").to_pylist() == ["pick"]
    assert output.field("id").to_pylist() == [7]
    assert metadata["camera_ceiling.encoding"] == "rgb8"
    assert metadata["camera_ceiling.height"] == 2
    assert metadata["camera_ceiling.width"] == 3
    assert json.loads(metadata["source_timestamps"]) == {
        "state_right": [0],
        "state_left": [0],
        "camera_wrist_right": [0],
        "camera_wrist_left": [0],
        "camera_head_left": [0],
        "camera_head_right": [0],
        "camera_ceiling": [5],
    }


@pytest.mark.parametrize("ending", ["quit", "STOP"])
def test_quit_exits_without_waiting_for_timer_close(monkeypatch, ending):
    pools = []

    class DecodePool(ThreadPoolExecutor):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            pools.append(self)

        def shutdown(self, **kwargs):
            self.shutdown_options = kwargs
            super().shutdown(**kwargs)

    def events():
        if ending == "quit":
            yield {"type": "INPUT", "id": "command", "value": pa.array(["quit"]), "metadata": {}}
        else:
            yield {"type": "STOP"}
        raise AssertionError("Observer consumed another event after shutdown")

    monkeypatch.setattr(observer.dora, "Node", events)
    monkeypatch.setattr(observer, "ThreadPoolExecutor", DecodePool)
    monkeypatch.delenv("OBSERVER", raising=False)
    observer.main()
    assert len(pools) == 1
    assert pools[0].shutdown_options == {"wait": True}


def test_qpos_accepts_canonical_payload():
    value = pa.array([{"qpos": [1.0, 2.0]}], type=QPOS_TYPE)

    assert _qpos(value).to_pylist() == [1.0, 2.0]


def test_qpos_accepts_full_state_without_copying():
    state_type = pa.struct(
        [
            ("qpos", pa.list_(pa.float32())),
            ("qvel", pa.list_(pa.float32())),
            ("motor_status", pa.list_(pa.string())),
        ]
    )
    value = pa.array(
        [{"qpos": [1.0, 2.0], "qvel": [0.0, 0.0], "motor_status": ["OK", "OK"]}],
        type=state_type,
    )
    qpos = _qpos(value)
    assert qpos.to_pylist() == [1.0, 2.0]
    assert (
        qpos.buffers()[1].address == value.field("qpos")[0].values.buffers()[1].address
    )


def test_qpos_rejects_legacy_flat_payload():
    with pytest.raises(ValueError, match="struct with qpos"):
        _qpos(pa.array([1.0, 2.0], type=pa.float32()))


def test_history_pads_startup_from_current_episode():
    timestamp = 2_000_000_000
    history = deque([(timestamp, pa.array([7]))])

    selected, selected_timestamps = _select_history_items(
        history,
        latest_timestamp=timestamp,
        delta_indices=(-32, 0),
        history_hz=30.0,
    )

    assert [item.to_pylist() for item in selected] == [[7], [7]]
    assert selected_timestamps == [timestamp, timestamp]


def test_history_selects_nearest_available_frames():
    history = deque(
        [
            (0, pa.array([0])),
            (1_000_000_000, pa.array([1])),
            (2_000_000_000, pa.array([2])),
        ]
    )

    selected, selected_timestamps = _select_history_items(
        history,
        latest_timestamp=2_000_000_000,
        delta_indices=(-30, 0),
        history_hz=30.0,
    )

    assert [item.to_pylist() for item in selected] == [[1], [2]]
    assert selected_timestamps == [1_000_000_000, 2_000_000_000]


def test_selected_snapshots_build_one_dense_history_output():
    snapshots = [
        _ObservationSnapshot(
            position=np.array([index, index + 0.5], dtype=np.float32),
            cameras={"camera_ceiling": np.full((2, 3, 3), index, dtype=np.uint8)},
            phase_classifier_result=None,
            phase_classifier_type=None,
            task_prompt=f"task-{index}",
            observation_id=index,
            source_timestamps={"state_right": index * 10, "camera_ceiling": index * 100},
        )
        for index in (1, 2)
    ]
    metadata = {}

    output = _build_output(snapshots, metadata)

    assert output.field("position").to_pylist() == [[1.0, 1.5], [2.0, 2.5]]
    camera = output.field("camera_ceiling")
    assert camera.offsets.to_pylist() == [0, 18, 36]
    assert camera[0].values.to_pylist() == [1] * 18
    assert camera[1].values.to_pylist() == [2] * 18
    assert output.field("task_prompt").to_pylist() == ["task-1", "task-2"]
    assert output.field("id").to_pylist() == [1, 2]
    assert metadata == {
        "source_timestamps": '{"state_right":[10,20],"camera_ceiling":[100,200]}',
        "camera_ceiling.encoding": "rgb8",
        "camera_ceiling.height": 2,
        "camera_ceiling.width": 3,
    }


def test_observation_metadata_contract(monkeypatch):
    """Rows run oldest to newest and carry snapshot and source times."""
    outputs, events = [], []
    day = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)

    def add(name, value=None, metadata=None):
        events.append(
            {"type": "INPUT", "id": name, "value": value, "metadata": metadata or {}}
        )

    def frame_time(index, camera):
        # dora-rs attaches the message send time to every event as a datetime.
        return day + datetime.timedelta(milliseconds=33 * index, microseconds=camera)

    def samples(index):
        for side, offset in (("right", 1), ("left", 2)):
            add(
                f"arm_{side}",
                _qpos_event([float(index)] * 8)["value"],
                # The arm driver's snapshot time wins over the message time.
                {
                    "timestamp": frame_time(index, 0),
                    "observation_timestamp": 1_000 * index + offset,
                },
            )
        for number, camera in enumerate(observer.CAMERA_ORDER):
            add(
                camera,
                _camera_event(index)["value"],
                {"timestamp": frame_time(index, number), "encoding": "jpeg"},
            )
        add("tick")

    identity = {"episode_attempt_id": "attempt", "episode_number": 4}
    add("command", pa.array(["start"]), identity)
    for side in ("right", "left"):
        add(f"arm_{side}_status", pa.array(["started"]), identity)
    for index in range(3):
        samples(index)

    class Node(list):
        def send_output(self, name, value, metadata):
            assert name == "observation"
            outputs.append((value, dict(metadata)))

    ticks = [1_000_000_000 + round(index * 1e9 / 30) for index in range(3)]
    clock = iter(ticks)
    monkeypatch.setattr(observer.time, "time_ns", lambda: next(clock))
    monkeypatch.setattr(observer.dora, "Node", lambda: Node(events))
    monkeypatch.setenv("OBSERVER", json.dumps({"history_delta_indices": [-1, 0]}))
    observer.main()

    def camera_ns(index, number):
        return math.ceil(frame_time(index, number).timestamp() * 1_000_000_000)

    assert len(outputs) == 3
    value, metadata = outputs[-1]
    assert value.field("position").to_pylist() == [[1.0] * 16, [2.0] * 16]
    assert value.field("id").to_pylist() == [1, 2]
    expected_sources = {
        "state_right": [1_001, 2_001],
        "state_left": [1_002, 2_002],
        **{
            camera: [camera_ns(1, number), camera_ns(2, number)]
            for number, camera in enumerate(observer.CAMERA_ORDER)
        },
    }
    sources = metadata.pop("source_timestamps")
    assert isinstance(sources, str)
    assert json.loads(sources) == expected_sources
    assert list(json.loads(sources)) == [
        "state_right",
        "state_left",
        *observer.CAMERA_ORDER,
    ]
    camera_metadata = {}
    for camera in observer.CAMERA_ORDER:
        camera_metadata[f"{camera}.encoding"] = "rgb8"
        camera_metadata[f"{camera}.height"] = 2
        camera_metadata[f"{camera}.width"] = 3
    assert metadata == {
        "episode_number": 4,
        "episode_attempt_id": "attempt",
        "timestamp": ticks[2],
        "history_hz": 30.0,
        "history_delta_indices": "-1,0",
        "history_timestamps": [ticks[1], ticks[2]],
        **camera_metadata,
    }
    assert all(type(item) is int for item in metadata["history_timestamps"])
    assert metadata["history_timestamps"][-1] == metadata["timestamp"]
    # The first observation pads the missing older row with the episode's first.
    first = outputs[0][1]
    assert first["history_timestamps"] == [ticks[0], ticks[0]]
    assert json.loads(first["source_timestamps"])["state_right"] == [1, 1]


def test_joint_state_source_time_follows_the_locked_field(monkeypatch):
    """A sample without the selected field stops the observer, as in the recorder."""
    events = [
        {
            "type": "INPUT",
            "id": "arm_right",
            "value": _qpos_event([0.0] * 8)["value"],
            "metadata": {"timestamp": 1, "observation_timestamp": 2},
        },
        {
            "type": "INPUT",
            "id": "arm_left",
            "value": _qpos_event([0.0] * 8)["value"],
            "metadata": {"timestamp": 3},
        },
    ]
    monkeypatch.setattr(observer.dora, "Node", lambda: events)
    monkeypatch.delenv("OBSERVER", raising=False)
    with pytest.raises(
        ValueError, match="arm_left.*locked timestamp field 'observation_timestamp'"
    ):
        observer.main()
