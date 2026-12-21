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

"""What one observation holds: its tables, their rows and times, and the arms' state."""

# ruff: noqa: D103

import datetime
import math

from conftest import (
    ATTEMPT,
    FRAME_NS,
    STATE_TYPE,
    Script,
    arm,
    camera,
    qpos,
    rows,
    selection,
)
import numpy as np
import pyarrow as pa
import pytest

import dora_openarm_observer.main as observer
from dora_openarm_observer.config import ConfigError


def test_an_observation_is_one_row_with_an_image_table_and_a_state_table(monkeypatch):
    script = Script()
    day = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)

    def frame_time(index, number):
        # dora-rs attaches the message send time to every event as a datetime.
        return day + datetime.timedelta(milliseconds=33 * index, microseconds=number)

    def camera_ns(index, number):
        return math.ceil(frame_time(index, number).timestamp() * 1_000_000_000)

    identity = {"episode_attempt_id": "attempt", "episode_number": 4}
    script.add(
        "config",
        selection(images=(-FRAME_NS, 0), states=(-2 * FRAME_NS, -FRAME_NS, 0)),
        ATTEMPT,
    )
    script.add("task_prompt", pa.array(["fold the towel"]), identity)
    script.add("phase_classifier_result", pa.array([{"phase": 2}]))
    script.start(**identity)
    for index in range(3):
        for side, offset in (("right", 1), ("left", 2)):
            script.add(
                f"arm_{side}",
                arm(float(index)),
                # The arm driver's snapshot time wins over the message time.
                {
                    "timestamp": frame_time(index, 0),
                    "observation_timestamp": 1_000 * index + offset,
                },
            )
        for number, name in enumerate(observer.CAMERA_ORDER):
            script.add(name, camera(index), {"timestamp": frame_time(index, number)})
        script.add("tick")

    ticks = [1_000_000_000 + index * FRAME_NS for index in range(3)]
    outputs = script.run(monkeypatch, ticks)
    assert len(outputs) == 3
    value, metadata = outputs[-1]

    # One row; what exists once per observation is a plain field of it.
    assert len(value) == 1
    assert value.type.names == [
        "id",
        "task_prompt",
        "phase_classifier_result",
        "images",
        "states",
    ]
    assert value.field("id").to_pylist() == [2]
    assert value.field("task_prompt").to_pylist() == ["fold the towel"]
    assert value.field("phase_classifier_result").to_pylist() == [{"phase": 2}]

    # Images: one row per history time, oldest first, each camera with its shape.
    images = value.field("images").values
    assert images.type.names == [
        "timestamp_ns",
        *observer.CAMERA_ORDER,
        "source_timestamp_ns",
    ]
    assert images.field("timestamp_ns").to_pylist() == ticks[1:]
    for number, name in enumerate(observer.CAMERA_ORDER):
        column = images.field(name)
        assert column.type == pa.fixed_shape_tensor(pa.uint8(), [2, 3, 3])
        pixels = column.to_numpy_ndarray()
        assert np.abs(pixels[0].astype(int) - 1).max() <= 2  # JPEG is lossy
        assert np.abs(pixels[1].astype(int) - 2).max() <= 2
        assert images.field("source_timestamp_ns").field(name).to_pylist() == [
            camera_ns(1, number),
            camera_ns(2, number),
        ]

    # States: their own history; every field of the arm but the CAN counters,
    # the right arm's values followed by the left arm's.
    states = rows(value, "states")
    assert [row["timestamp_ns"] for row in states] == ticks
    assert [row["source_timestamp_ns"] for row in states] == [
        {"right": 1_000 * index + 1, "left": 1_000 * index + 2} for index in range(3)
    ]
    assert states[-1]["state"] == {
        "qpos": [2.0] * 16,
        "qvel": [-2.0] * 16,
        "tmos": [2] * 16,
        "motor_status": ["OK"] * 16,
    }

    assert metadata == {
        "timestamp": ticks[2],
        "episode_number": 4,
        "episode_attempt_id": "attempt",
        "state_parts": ["right", "left"],
        "state_part_sizes": [8, 8],
        "image_history_dt_ns": [-FRAME_NS, 0],
        "state_history_dt_ns": [-2 * FRAME_NS, -FRAME_NS, 0],
        **{f"{name}.encoding": "rgb8" for name in observer.CAMERA_ORDER},
    }
    # The first observation pads the missing older rows with the episode's first.
    first = outputs[0][0]
    assert [row["timestamp_ns"] for row in rows(first, "states")] == [ticks[0]] * 3
    assert qpos(first) == [[0.0] * 16] * 3


def test_history_rows_are_the_snapshots_nearest_to_the_times_asked_for(monkeypatch):
    script = Script()
    script.add("config", selection(images=(-100, 0), states=(-260, -40, 0)), ATTEMPT)
    script.start()
    for index in range(4):
        script.samples(index)
    outputs = script.run(monkeypatch, ticks=[1_000, 1_100, 1_200, 1_300])
    value = outputs[-1][0]
    assert [row["timestamp_ns"] for row in rows(value, "images")] == [1_200, 1_300]
    # 1040 lies nearest to 1000; 1260 nearest to 1300, the current snapshot.
    assert [row["timestamp_ns"] for row in rows(value, "states")] == [
        1_000,
        1_300,
        1_300,
    ]


def test_no_camera_sent_leaves_the_image_rows_with_their_times(monkeypatch):
    script = Script()
    script.add("config", selection(cameras=[], images=(-FRAME_NS, 0)), ATTEMPT)
    script.start()
    script.arms_only(1)
    script.arms_only(2)
    outputs = script.run(monkeypatch, ticks=[FRAME_NS, 2 * FRAME_NS])
    value, metadata = outputs[-1]
    assert value.field("images").values.type.names == ["timestamp_ns"]
    assert [row["timestamp_ns"] for row in rows(value, "images")] == [
        FRAME_NS,
        2 * FRAME_NS,
    ]
    assert not [key for key in metadata if key.endswith(".encoding")]


def test_an_arm_that_is_not_configured_is_not_observed(monkeypatch):
    """Its wires may still be there; its state and wrist camera stay out."""
    script = Script(("right",))
    script.add("config", selection(), ATTEMPT)
    script.start()
    for value in (1, 2):
        script.add("arm_left", arm(float(value)), {"timestamp": value})
        script.add("camera_wrist_left", camera(value), {"timestamp": value})
        script.samples(value)
    outputs = script.run(monkeypatch)
    assert [qpos(value) for value, _ in outputs] == [[[1.0] * 8], [[2.0] * 8]]
    assert outputs[0][1]["state_parts"] == ["right"]
    assert "camera_wrist_left" not in rows(outputs[0][0], "images")[0]


def test_an_arm_state_must_be_the_one_row_struct_of_lists():
    value = arm(1.0, joints=2)
    assert list(observer._arm_state(value)) == ["qpos", "qvel", "tmos", "motor_status"]
    for bad in (
        pa.array([1.0, 2.0], type=pa.float32()),  # a flat position array
        pa.array([{"qvel": [1.0]}]),  # no qpos
        pa.array([{"qpos": [1.0], "qvel": None}], type=STATE_TYPE),  # a field missing
    ):
        with pytest.raises(ValueError, match="Arm state"):
            observer._arm_state(bad)


@pytest.mark.parametrize(
    ("config", "match"),
    [
        # An observer of the right arm only has no left wrist camera to send.
        (selection(cameras=["camera_wrist_left"]), "camera_wrist_left"),
        (pa.array(["all"]), "Invalid config message"),
    ],
)
def test_an_invalid_config_stops_the_observer(monkeypatch, config, match):
    script = Script(arms=("right",))
    script.add("config", config)
    with pytest.raises(ConfigError, match=match):
        script.run(monkeypatch)
