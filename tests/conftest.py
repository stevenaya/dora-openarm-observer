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

"""Scripted events for the real observer loop, and readers of what it sent."""

# ruff: noqa: D102, D103, D107

import json
import os

import cv2
import numpy as np
import pyarrow as pa
import pytest

import dora_openarm_observer.main as observer
from dora_openarm_observer.source_time import to_ns

STATE_TYPE = pa.struct(
    [
        ("qpos", pa.list_(pa.float32())),
        ("qvel", pa.list_(pa.float32())),
        ("tmos", pa.list_(pa.int32())),
        ("motor_status", pa.list_(pa.string())),
        ("bus", pa.struct([("bus_off", pa.int64())])),
    ]
)
# The policy node's observer_config.
CONFIG_TYPE = pa.struct(
    [
        ("cameras", pa.list_(pa.string())),
        ("image_history_dt_ns", pa.list_(pa.int64())),
        ("state_history_dt_ns", pa.list_(pa.int64())),
        (
            "resize",
            pa.list_(
                pa.struct(
                    [
                        ("camera", pa.string()),
                        ("source", pa.list_(pa.int64())),
                        ("crop", pa.list_(pa.int64())),
                        ("size", pa.list_(pa.int64())),
                        ("interpolation", pa.string()),
                    ]
                )
            ),
        ),
    ]
)
FRAME_NS = 33_333_333
# The cameras of the scripts; the observer has those that are wired.
CAMERAS = (
    "camera_wrist_right",
    "camera_wrist_left",
    "camera_head_left",
    "camera_head_right",
    "camera_ceiling",
)
# The identity of the episode in tests that have only one.
ATTEMPT = {"episode_attempt_id": "attempt"}
# Doubles the ceiling camera's frames, which camera() makes 3x2.
CEILING_UP = {
    "camera": "camera_ceiling",
    "source": [3, 2],
    "crop": [0, 0, 3, 2],
    "size": [6, 4],
    "interpolation": "linear",
}


def jpeg(image):
    encoded, data = cv2.imencode(".jpg", image)
    assert encoded
    return pa.array(data.reshape(-1), type=pa.uint8())


def camera(value):
    """Encode a 3x2 frame of one grey value (``value`` modulo 256)."""
    return jpeg(np.full((2, 3, 3), value % 256, dtype=np.uint8))


def arm(value, joints=8):
    return pa.array(
        [
            {
                "qpos": [value] * joints,
                "qvel": [-value] * joints,
                "tmos": [int(value)] * joints,
                "motor_status": ["OK"] * joints,
                "bus": {"bus_off": 0},
            }
        ],
        type=STATE_TYPE,
    )


def selection(cameras=None, images=(0,), states=(0,), resize=()):
    return pa.array(
        [
            {
                "cameras": cameras,
                "image_history_dt_ns": list(images),
                "state_history_dt_ns": list(states),
                "resize": list(resize),
            }
        ],
        type=CONFIG_TYPE,
    )


@pytest.fixture(autouse=True)
def _no_outside_settings(monkeypatch):
    """Take settings only from what a test gives, not from the shell running it."""
    for name in os.environ:
        if name.startswith("OBSERVER_") or name in (
            "OPENARM_CONFIG",
            "DORA_NODE_CONFIG",
        ):
            monkeypatch.delenv(name)


class Script:
    """Events for one run of the observer loop, and what it sent.

    The inputs wired are those the script sends, and ``wired`` besides. Every
    message carries Dora's send time, ``timestamp``: the one it is given, or
    the latest given before it.
    """

    def __init__(self, arms=("right", "left"), extras=None, wired=(), regions=None):
        self.arms, self.events, self.outputs = arms, [], []
        self.extras, self.wired, self.regions = extras or {}, set(wired), regions or {}
        self.clock = 0  # the observer's monotonic clock, in ns
        self.sent = 0  # the send time of the latest message, in ns

    def add(self, name, value=None, metadata=None):
        metadata = dict(metadata or {})
        if name.startswith("camera_"):
            # The camera node says how every frame is sent.
            metadata.setdefault("encoding", "jpeg")
        if "timestamp" in metadata:
            self.sent = max(self.sent, to_ns(metadata["timestamp"]))
        else:
            metadata["timestamp"] = self.sent
        self.events.append(
            {"type": "INPUT", "id": name, "value": value, "metadata": metadata}
        )

    def wait(self, ms):
        """Let ``ms`` milliseconds pass before the next event."""
        self.events.append({"type": "WAIT", "ns": ms * 1_000_000})

    def start(self, prompt=None, timestamp=None, **identity):
        """Start (sent at ``timestamp``), the prompt if one is given, and both arms' answer."""
        identity = identity or ATTEMPT
        sent = {} if timestamp is None else {"timestamp": timestamp}
        self.add("command", pa.array(["start"]), {**identity, **sent})
        if prompt is not None:
            self.add("task_prompt", pa.array([prompt]), identity)
        for side in self.arms:
            self.add(f"arm_{side}_status", pa.array(["started"]), identity)

    def samples(self, value, tick=True):
        """Add a sample of every arm and camera, source time ``value``; then a tick."""
        for side in self.arms:
            self.add(f"arm_{side}", arm(float(value)), {"timestamp": value})
        for name in CAMERAS:
            if name == "camera_wrist_left" and "left" not in self.arms:
                continue
            self.add(name, camera(value), {"timestamp": value})
        if tick:
            self.add("tick")

    def arms_only(self, value):
        """Add a sample of every arm and no camera; then a tick."""
        for side in self.arms:
            self.add(f"arm_{side}", arm(float(value)), {"timestamp": value})
        self.add("tick")

    def run(self, monkeypatch, times=None):
        """Run the observer on the events; ``times``: its wall clock at each observation."""
        script = self
        wired = {event["id"] for event in self.events if "id" in event} | self.wired

        class Node(list):
            def node_config(self):
                return {"inputs": dict.fromkeys(wired, "source/output"), "outputs": []}

            def __iter__(self):
                for event in super().__iter__():
                    if event["type"] == "WAIT":
                        script.clock += event["ns"]
                        continue
                    yield event

            def send_output(self, name, value, metadata):
                assert name == "observation"
                script.outputs.append((value, dict(metadata)))

        if times is not None:
            clock = iter(times)
            monkeypatch.setattr(observer.time, "time_ns", lambda: next(clock))
        monkeypatch.setattr(observer.time, "monotonic_ns", lambda: script.clock)
        monkeypatch.setattr(observer.dora, "Node", lambda: Node(self.events))
        observer.main(
            [
                "--arms",
                json.dumps(list(self.arms)),
                "--extras",
                json.dumps(self.extras),
                "--regions",
                json.dumps(self.regions),
            ]
        )
        return self.outputs


def rows(value, table):
    """Return the rows of one of the observation's two tables as Python values."""
    return value.field(table).to_pylist()[0]


def qpos(value):
    return [row["state"]["qpos"] for row in rows(value, "states")]


def source_times(value, camera):
    return [row["source_timestamp_ns"][camera] for row in rows(value, "images")]
