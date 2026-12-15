"""Separate state sampling must not add image rows or reuse an old episode."""
# ruff: noqa: D103

from collections import deque
import json

import cv2
import numpy as np
import pyarrow as pa
import pytest

from dora_openarm_observer import main as observer


def snapshot(index):
    return observer._ObservationSnapshot(
        np.full(16, index, np.float32),
        {name: np.full((2, 3, 3), index, np.uint8) for name in observer.CAMERA_ORDER},
        None, None, "test", index,
        {
            "state_right": 10 * index + 1,
            "state_left": 10 * index + 2,
            **{name: 10 * index + 3 for name in observer.CAMERA_ORDER},
        },
    )


def test_five_image_rows_and_seven_states_are_independent():
    history = deque((round(i * 1e9 / 30), snapshot(i)) for i in range(31))
    slow = (-24, -18, -12, -6, 0)
    fast = tuple(range(-6, 1))
    images, image_times = observer._select_history_items(history, history[-1][0], slow, 30)
    states, state_times = observer._select_history_items(history, history[-1][0], fast, 30)
    metadata = {}
    plain = observer._build_output(images, {})
    split = observer._build_output(images, metadata, state_snapshots=states)
    assert len(split) == 5
    for name in plain.type.names:
        assert split.field(name).equals(plain.field(name))
    field = split.field("state_history")
    assert field.type == pa.list_(pa.list_(pa.float32()))
    # The state matrix sits on the last row: the current frame.
    assert field.to_pylist()[:4] == [None] * 4
    np.testing.assert_array_equal(field[-1].as_py(), [[i] * 16 for i in range(24, 31)])
    assert image_times == [round(i * 1e9 / 30) for i in (6, 12, 18, 24, 30)]
    assert state_times == [round(i * 1e9 / 30) for i in range(24, 31)]
    # The auxiliary matrix adds hundreds of bytes, not another image history.
    assert split.nbytes - plain.nbytes < 1024
    sources = json.loads(metadata["source_timestamps"])
    assert sources["state_left"] == [10 * i + 2 for i in (6, 12, 18, 24, 30)]
    assert sources["camera_ceiling"] == [10 * i + 3 for i in (6, 12, 18, 24, 30)]
    # State rows only have joint-state streams.
    assert json.loads(metadata["state_history_source_timestamps"]) == {
        "state_right": [10 * i + 1 for i in range(24, 31)],
        "state_left": [10 * i + 2 for i in range(24, 31)],
    }


def test_state_window_can_be_longer_than_image_window_and_resets(monkeypatch):
    outputs, events = [], []
    qtype = pa.struct([("qpos", pa.list_(pa.float32()))])
    def add(name, value=None, metadata=None):
        events.append({"type": "INPUT", "id": name, "value": value, "metadata": metadata or {}})
    def start(attempt):
        metadata = {"episode_attempt_id": attempt}
        add("command", pa.array(["start"]), metadata)
        for side in ("right", "left"):
            add("arm_" + side + "_status", pa.array(["started"]), metadata)
    def samples(index):
        for side in ("right", "left"):
            add("arm_" + side, pa.array([{"qpos": [float(index)] * 8}], type=qtype),
                {"timestamp": 7, "observation_timestamp": 100 + index})
        ok, jpeg = cv2.imencode(".jpg", np.full((2, 3, 3), index, np.uint8))
        assert ok
        for camera in observer.CAMERA_ORDER:
            add(camera, pa.array(jpeg.reshape(-1)), {"timestamp": 200 + index})
        add("tick")
    start("first")
    for index in range(16):
        samples(index)
    add("command", pa.array(["stop"]))
    start("second")
    samples(99)
    class Node(list):
        def send_output(self, name, value, metadata):
            outputs.append((value, dict(metadata)))
    times = iter(1_000_000_000 + round(i * 1e9 / 30) for i in range(17))
    monkeypatch.setattr(observer.time, "time_ns", lambda: next(times))
    monkeypatch.setattr(observer.dora, "Node", lambda: Node(events))
    monkeypatch.setenv("OBSERVER", json.dumps({"history_delta_indices": [0],
        "state_history_delta_indices": [-12, 0], "state_history_hz": 30}))
    observer.main()
    assert len(outputs) == 17
    value, meta = outputs[15]
    np.testing.assert_array_equal(value.field("state_history")[0].as_py(), [[3] * 16, [15] * 16])
    assert meta["history_timestamps"] == [meta["timestamp"]]
    assert meta["state_history_timestamps"] == [1_000_000_000 + round(3 * 1e9 / 30), meta["timestamp"]]
    assert json.loads(meta["source_timestamps"])["state_right"] == [115]
    assert json.loads(meta["source_timestamps"])["camera_ceiling"] == [215]
    assert json.loads(meta["state_history_source_timestamps"]) == {
        "state_right": [103, 115], "state_left": [103, 115]}
    value, meta = outputs[-1]
    assert meta["episode_attempt_id"] == "second" and meta["state_history_delta_indices"] == "-12,0"
    assert meta["state_history_hz"] == 30
    assert meta["state_history_timestamps"] == [meta["timestamp"]] * 2
    assert json.loads(meta["state_history_source_timestamps"])["state_left"] == [199, 199]
    np.testing.assert_array_equal(value.field("state_history")[0].as_py(), [[99] * 16] * 2)


def test_no_state_history_keys_without_independent_state_history():
    metadata = {}
    output = observer._build_output([snapshot(1), snapshot(2)], metadata)
    assert "state_history" not in output.type.names
    assert "state_history_source_timestamps" not in metadata


@pytest.mark.parametrize("settings", [
    {"state_history_delta_indices": [-1, -1, 0]},
    {"state_history_delta_indices": [0, -1]},
    {"state_history_delta_indices": [-1]},
    {"state_history_delta_indices": [-1, 0], "state_history_hz": 0},
    {"state_history_delta_indices": [-1, 0], "history_delta_indices": [-2]},
])
def test_invalid_independent_history_fails_before_node_start(monkeypatch, settings):
    monkeypatch.setattr(observer.dora, "Node", lambda: pytest.fail("Node started"))
    monkeypatch.setenv("OBSERVER", json.dumps(settings))
    with pytest.raises(ValueError, match="OBSERVER"):
        observer.main()
