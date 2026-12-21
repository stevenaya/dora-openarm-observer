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

"""What the observer sends, run as the real loop on scripted events."""

# ruff: noqa: D102, D103, D107

from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import math

import cv2
import numpy as np
import pyarrow as pa
import pytest

import dora_openarm_observer.main as observer
from dora_openarm_observer.config import ConfigError

STATE_TYPE = pa.struct(
    [
        ("qpos", pa.list_(pa.float32())),
        ("qvel", pa.list_(pa.float32())),
        ("tmos", pa.list_(pa.int32())),
        ("motor_status", pa.list_(pa.string())),
        ("bus", pa.struct([("bus_off", pa.int64())])),
    ]
)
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


def camera(value):
    image = np.full((2, 3, 3), value, dtype=np.uint8)
    encoded, jpeg = cv2.imencode(".jpg", image)
    assert encoded
    return pa.array(jpeg.reshape(-1), type=pa.uint8())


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


# The identity of the episode in tests that have only one.
ATTEMPT = {"episode_attempt_id": "attempt"}


class Script:
    """Events for one run of the observer loop, and what it sent."""

    def __init__(self, arms=("right", "left")):
        self.arms, self.events, self.outputs = arms, [], []
        self.clock = 0  # the observer's monotonic clock, in ns

    def wait(self, ms):
        """Let ``ms`` milliseconds pass before the next event."""
        self.events.append({"type": "WAIT", "ns": ms * 1_000_000})

    def add(self, name, value=None, metadata=None):
        self.events.append(
            {"type": "INPUT", "id": name, "value": value, "metadata": metadata or {}}
        )

    def start(self, **identity):
        identity = identity or ATTEMPT
        self.add("command", pa.array(["start"]), identity)
        for side in self.arms:
            self.add(f"arm_{side}_status", pa.array(["started"]), identity)

    def samples(self, value, tick=True):
        for side in self.arms:
            self.add(f"arm_{side}", arm(float(value)), {"timestamp": value})
        for name in observer.CAMERA_ORDER:
            if name == "camera_wrist_left" and "left" not in self.arms:
                continue
            self.add(name, camera(value), {"timestamp": value})
        if tick:
            self.add("tick")

    def run(self, monkeypatch, ticks=None):
        script = self

        class Node(list):
            def __iter__(self):
                for event in super().__iter__():
                    if event["type"] == "WAIT":
                        script.clock += event["ns"]
                        continue
                    yield event

            def send_output(self, name, value, metadata):
                assert name == "observation"
                script.outputs.append((value, dict(metadata)))

        if ticks is not None:
            clock = iter(ticks)
            monkeypatch.setattr(observer.time, "time_ns", lambda: next(clock))
        monkeypatch.setattr(observer.time, "monotonic_ns", lambda: script.clock)
        monkeypatch.setattr(observer.dora, "Node", lambda: Node(self.events))
        monkeypatch.setenv("OBSERVER", json.dumps({"arms": list(self.arms)}))
        observer.main()
        return self.outputs


def rows(value, table):
    """Return the rows of one of the observation's two tables as Python values."""
    return value.field(table).to_pylist()[0]


def qpos(value):
    return [row["state"]["qpos"] for row in rows(value, "states")]


@pytest.mark.parametrize("arms", [("right", "left"), ("right",)])
def test_start_waits_for_current_arms_and_fresh_observations(monkeypatch, arms):
    script = Script(arms)

    def status(side, value, metadata=None):
        script.add(f"arm_{side}_status", pa.array([value]), metadata)

    for side in arms:
        status(side, "started")  # Startup status must not satisfy the next Start.
    for attempt in range(2):
        identity = {"episode_attempt_id": str(attempt)}
        script.add("config", selection(), identity)
        script.add("command", pa.array(["start"]), identity)
        script.samples(1)
        for side in arms:
            status(side, "stopped")
            status(side, "started", {"episode_attempt_id": "old"})
        script.samples(2)
        for side in arms[:-1]:
            status(side, "started", identity)
            script.samples(3)
        script.samples(4, tick=False)
        # Buffered during startup; must not become the first observation.
        status(arms[-1], "started", identity)
        script.add("tick")
        script.samples(10 + attempt)
        for side in arms:
            status(side, "aligned")
        script.add("tick")  # Alignment status must not restart history/observation IDs.
        script.add("command", pa.array(["intervene"]))
        script.samples(20)

    outputs = script.run(monkeypatch)
    assert len(outputs) == 4
    for index, (value, metadata) in enumerate(outputs):
        assert qpos(value) == [[10 + index // 2] * (8 * len(arms))]
        assert value.field("id").to_pylist() == [index % 2]
        assert metadata["episode_attempt_id"] == str(index // 2)
        assert metadata["state_parts"] == list(arms)
        assert metadata["state_part_sizes"] == [8] * len(arms)


def test_an_arm_that_is_not_configured_is_not_observed(monkeypatch):
    """Its wires may still be there; its state and wrist camera stay out."""
    script = Script(("right",))
    identity = {"episode_attempt_id": "attempt"}
    script.add("config", selection(), identity)
    script.start(**identity)
    for value in (1, 2):
        script.add("arm_left", arm(float(value)), {"timestamp": value})
        script.add("camera_wrist_left", camera(value), {"timestamp": value})
        script.samples(value)
    outputs = script.run(monkeypatch)
    assert len(outputs) == 2
    for index, (value, metadata) in enumerate(outputs):
        assert qpos(value) == [[index + 1] * 8]
        assert metadata["state_parts"] == ["right"]
        assert "camera_wrist_left" not in rows(value, "images")[0]


def test_observation_is_one_row_with_an_image_table_and_a_state_table(monkeypatch):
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
        {"episode_attempt_id": "attempt"},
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
        assert pixels.shape == (2, 2, 3, 3)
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
    assert value.field("states").values.field("state").field("qpos").type == pa.list_(
        pa.float32()
    )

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


def test_observations_wait_for_the_config_of_their_own_start(monkeypatch):
    script = Script()

    def attempt(name):
        return {"episode_attempt_id": name}

    # The config may come before its Start ...
    script.add("config", selection(), attempt("a"))
    script.start(**attempt("a"))
    script.samples(1)
    # ... or after it: what was selected for the episode before does not count.
    script.start(**attempt("b"))
    script.samples(2)
    script.add("config", selection(cameras=[]), attempt("b"))
    script.samples(3)
    # A task change renames the attempt without a Start; the selection stays.
    script.add("task_prompt", pa.array(["another task"]), attempt("c"))
    script.samples(4)

    outputs = script.run(monkeypatch)
    assert [qpos(value) for value, _ in outputs] == [
        [[1.0] * 16],
        [[3.0] * 16],
        [[4.0] * 16],
    ]
    assert [metadata["episode_attempt_id"] for _, metadata in outputs] == [
        "a",
        "b",
        "c",
    ]
    # Each episode is built from its own selection: every camera, then none.
    sent = [
        observer.CAMERA_ORDER[0]
        in [field.name for field in value.field("images").type.value_type]
        for value, _ in outputs
    ]
    assert sent == [True, False, False]


def test_nothing_is_sent_before_a_config_and_a_new_one_applies_to_the_next_tick(
    monkeypatch,
):
    script = Script()
    script.start()
    script.samples(0)  # No config yet: no observation.
    script.add("config", selection(), ATTEMPT)
    for index in (1, 2):
        script.samples(index)
    # The policy node asks for something else in mid-episode.
    script.add(
        "config",
        selection(cameras=["camera_ceiling"], images=(-FRAME_NS, 0), states=(0,)),
        ATTEMPT,
    )
    script.samples(3)
    script.add("config", selection(cameras=[]), ATTEMPT)
    script.samples(4)
    ticks = [index * FRAME_NS for index in range(1, 5)]
    outputs = script.run(monkeypatch, ticks)

    assert [value.field("id").to_pylist() for value, _ in outputs] == [
        [0],
        [1],
        [2],
        [3],
    ]
    value, metadata = outputs[1]
    assert value.field("images").values.type.names[1:-1] == list(observer.CAMERA_ORDER)
    # The snapshots taken before the new config are still there to select from.
    value, metadata = outputs[2]
    images = value.field("images").values
    assert images.type.names == [
        "timestamp_ns",
        "camera_ceiling",
        "source_timestamp_ns",
    ]
    assert images.field("timestamp_ns").to_pylist() == ticks[1:3]
    assert metadata["image_history_dt_ns"] == [-FRAME_NS, 0]
    assert [key for key in metadata if key.endswith(".encoding")] == [
        "camera_ceiling.encoding"
    ]
    # No camera at all: the image rows only say when they would have been taken.
    value, metadata = outputs[3]
    assert value.field("images").values.type.names == ["timestamp_ns"]
    assert qpos(value) == [[4.0] * 16]


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (selection(cameras=["camera_floor"]), "camera_floor"),
        (selection(cameras=["camera_wrist_left"]), "camera_wrist_left"),
        (selection(images=(0, -1)), "image_history_dt_ns"),
        (selection(states=()), "state_history_dt_ns"),
        (pa.array([{"cameras": None}]), "image_history_dt_ns"),
        (pa.array(["all"]), "Invalid config message"),
    ],
)
def test_an_invalid_config_stops_the_observer(monkeypatch, config, match):
    # Only the right arm: its observer has no left wrist camera to send.
    script = Script(arms=("right",))
    script.add("config", config)
    with pytest.raises(ConfigError, match=match):
        script.run(monkeypatch)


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
            yield {
                "type": "INPUT",
                "id": "command",
                "value": pa.array(["quit"]),
                "metadata": {},
            }
        else:
            yield {"type": "STOP"}
        raise AssertionError("Observer consumed another event after shutdown")

    monkeypatch.setattr(observer.dora, "Node", events)
    monkeypatch.setattr(observer, "ThreadPoolExecutor", DecodePool)
    monkeypatch.delenv("OBSERVER", raising=False)
    observer.main()
    assert len(pools) == 1
    assert pools[0].shutdown_options == {"wait": True}


def test_arm_state_is_read_in_place_and_must_be_the_canonical_struct():
    value = arm(1.0, joints=2)
    state = observer._arm_state(value)
    assert list(state) == ["qpos", "qvel", "tmos", "motor_status"]
    assert (
        state["qpos"].buffers()[1].address
        == value.field("qpos")[0].values.buffers()[1].address
    )
    with pytest.raises(ValueError, match="struct with qpos"):
        observer._arm_state(pa.array([1.0, 2.0], type=pa.float32()))
    with pytest.raises(ValueError, match="qpos must be list<float32>"):
        observer._arm_state(pa.array([{"qvel": [1.0]}]))
    with pytest.raises(ValueError, match="qvel must be a list and cannot be null"):
        observer._arm_state(pa.array([{"qpos": [1.0], "qvel": None}], type=STATE_TYPE))


def test_joint_state_source_time_follows_the_locked_field(monkeypatch):
    """A sample without the selected field stops the observer, as in the recorder."""
    events = [
        {
            "type": "INPUT",
            "id": "arm_right",
            "value": arm(0.0),
            "metadata": {"timestamp": 1, "observation_timestamp": 2},
        },
        {
            "type": "INPUT",
            "id": "arm_left",
            "value": arm(0.0),
            "metadata": {"timestamp": 3},
        },
    ]
    monkeypatch.setattr(observer.dora, "Node", lambda: events)
    monkeypatch.delenv("OBSERVER", raising=False)
    with pytest.raises(
        ValueError, match="arm_left.*locked timestamp field 'observation_timestamp'"
    ):
        observer.main()


def test_a_start_without_an_attempt_id_stops_the_observer(monkeypatch):
    script = Script()
    script.add("command", pa.array(["start"]))
    with pytest.raises(RuntimeError, match="episode_attempt_id"):
        script.run(monkeypatch)


def test_an_arm_that_becomes_ready_again_after_a_task_change_is_accepted(monkeypatch):
    """Its status names the Start, not the attempt the task change began."""
    script = Script()
    script.add("config", selection(), ATTEMPT)
    script.start()
    script.samples(1)
    script.add("task_prompt", pa.array(["another task"]), {"episode_attempt_id": "b"})
    script.add("arm_left_status", pa.array(["stopped"]))
    script.samples(2)
    script.add("arm_left_status", pa.array(["started"]), {"episode_attempt_id": "b"})
    script.samples(3)
    script.add("arm_left_status", pa.array(["started"]), ATTEMPT)
    script.samples(4)

    outputs = script.run(monkeypatch)
    assert [qpos(value) for value, _ in outputs] == [[[1.0] * 16], [[4.0] * 16]]
    assert [metadata["episode_attempt_id"] for _, metadata in outputs] == [
        "attempt",
        "b",
    ]


def test_images_are_sent_in_rgb_channel_order(monkeypatch):
    script = Script()
    script.add("config", selection(cameras=["camera_ceiling"]), ATTEMPT)
    script.start()
    script.samples(1, tick=False)
    blue = np.zeros((16, 16, 3), dtype=np.uint8)
    blue[..., 0] = 255  # OpenCV encodes from blue, green, red.
    encoded, jpeg = cv2.imencode(".jpg", blue)
    assert encoded
    script.add("camera_ceiling", pa.array(jpeg.reshape(-1)), {"timestamp": 2})
    script.add("tick")

    ((value, metadata),) = script.run(monkeypatch)
    image = value.field("images").values.field("camera_ceiling").to_numpy_ndarray()
    assert image.shape == (1, 16, 16, 3)
    red, green, blue = image[0].reshape(-1, 3).mean(axis=0)
    assert blue > 200 and red < 50 and green < 50
    assert metadata["camera_ceiling.encoding"] == "rgb8"


def jpeg(image):
    encoded, data = cv2.imencode(".jpg", image)
    assert encoded
    return pa.array(data.reshape(-1), type=pa.uint8())


def test_named_cameras_are_cut_and_resized_as_the_config_says(monkeypatch):
    """Each named camera gets its own box, size and algorithm; the others go as captured."""
    rng = np.random.default_rng(0)
    frames = {
        name: cv2.resize(
            rng.integers(0, 256, (12, 16, 3), dtype=np.uint8),
            (64, 48),
            interpolation=cv2.INTER_CUBIC,
        )
        for name in ("camera_ceiling", "camera_head_left")
    }
    resize = [
        {
            "camera": "camera_ceiling",
            "source": [64, 48],
            "crop": [5, 3, 61, 45],
            "size": [20, 14],
            "interpolation": "area",
        },
        {
            "camera": "camera_head_left",
            "source": [64, 48],
            "crop": [0, 6, 64, 42],
            "size": [24, 18],
            "interpolation": "linear",
        },
    ]
    sent = ["camera_ceiling", "camera_head_left", "camera_wrist_right"]
    script = Script()
    script.add("config", selection(cameras=sent, resize=resize), ATTEMPT)
    script.start()
    script.samples(1, tick=False)
    for name, image in frames.items():
        script.add(name, jpeg(image), {"timestamp": 2})
    script.add("tick")

    ((value, _),) = script.run(monkeypatch)
    images = value.field("images").values
    for item, algorithm in zip(resize, (cv2.INTER_AREA, cv2.INTER_LINEAR)):
        name = item["camera"]
        x0, y0, x1, y1 = item["crop"]
        decoded = cv2.imdecode(jpeg(frames[name]).to_numpy(), cv2.IMREAD_COLOR_RGB)
        expected = cv2.resize(
            decoded[y0:y1, x0:x1], tuple(item["size"]), interpolation=algorithm
        )
        image = images.field(name).to_numpy_ndarray()[0]
        assert image.shape == (item["size"][1], item["size"][0], 3)
        assert np.array_equal(image, expected)
    # Not named: sent as the camera delivered it.
    assert images.field("camera_wrist_right").to_numpy_ndarray()[0].shape == (2, 3, 3)


CEILING_UP = {
    "camera": "camera_ceiling",
    "source": [3, 2],  # what camera() makes
    "crop": [0, 0, 3, 2],
    "size": [6, 4],
    "interpolation": "linear",
}


def test_a_frame_of_another_size_than_the_resize_expects_stops_the_observer(
    monkeypatch,
):
    script = Script()
    resize = [{**CEILING_UP, "source": [960, 600], "crop": [0, 0, 960, 600]}]
    script.add("config", selection(resize=resize), ATTEMPT)
    script.start()
    script.samples(1)
    with pytest.raises(ValueError, match="camera_ceiling is 3x2"):
        script.run(monkeypatch)


def source_times(value, camera):
    return [row["source_timestamp_ns"][camera] for row in rows(value, "images")]


def test_a_camera_that_is_not_sent_holds_nothing_back(monkeypatch):
    """Neither waited for nor decoded: one that sends nothing, or garbage, changes nothing."""
    script = Script()
    script.add("config", selection(cameras=["camera_ceiling"]), ATTEMPT)
    script.start()
    for side in script.arms:
        script.add(f"arm_{side}", arm(1.0), {"timestamp": 1})
    script.add("camera_ceiling", camera(1), {"timestamp": 1})
    script.add(
        "camera_head_left", pa.array(b"no jpeg", type=pa.uint8()), {"timestamp": 1}
    )
    script.add("tick")

    ((value, metadata),) = script.run(monkeypatch)
    assert list(rows(value, "images")[0]) == [
        "timestamp_ns",
        "camera_ceiling",
        "source_timestamp_ns",
    ]


def test_a_camera_added_later_fills_the_rows_before_it_with_its_first_image(
    monkeypatch,
):
    script = Script()
    script.add(
        "config",
        selection(cameras=["camera_head_left"], images=(-FRAME_NS, 0)),
        ATTEMPT,
    )
    script.start()
    script.samples(1)
    both = ["camera_head_left", "camera_ceiling"]
    script.add("config", selection(cameras=both, images=(-FRAME_NS, 0)), ATTEMPT)
    script.samples(2)
    outputs = script.run(monkeypatch, ticks=[FRAME_NS, 2 * FRAME_NS])

    value = outputs[1][0]
    # The rows keep their times; the head camera has both, the ceiling only the second.
    assert [row["timestamp_ns"] for row in rows(value, "images")] == [
        FRAME_NS,
        2 * FRAME_NS,
    ]
    assert source_times(value, "camera_head_left") == [1, 2]
    assert source_times(value, "camera_ceiling") == [2, 2]


def test_a_camera_resized_otherwise_starts_only_its_own_history_over(monkeypatch):
    script = Script()
    script.add(
        "config", selection(images=(-FRAME_NS, 0), states=(-FRAME_NS, 0)), ATTEMPT
    )
    script.start()
    script.samples(1)
    resized = selection(
        images=(-FRAME_NS, 0), states=(-FRAME_NS, 0), resize=[CEILING_UP]
    )
    script.add("config", resized, ATTEMPT)
    script.samples(2)
    outputs = script.run(monkeypatch, ticks=[FRAME_NS, 2 * FRAME_NS])

    value = outputs[1][0]
    # The ceiling's images before the change were cut otherwise: only the new one is used.
    assert source_times(value, "camera_ceiling") == [2, 2]
    ceiling = value.field("images").values.field("camera_ceiling")
    assert ceiling.to_numpy_ndarray().shape == (2, 4, 6, 3)
    # Every other camera and the state keep their history.
    assert source_times(value, "camera_head_left") == [1, 2]
    assert qpos(value) == [[1.0] * 16, [2.0] * 16]


def test_a_camera_no_longer_sent_leaves_the_history(monkeypatch):
    """Sent again later, it starts over as a new camera: its old images are gone."""
    both = ["camera_head_left", "camera_ceiling"]
    script = Script()
    script.add(
        "config", selection(cameras=both, images=(-2 * FRAME_NS, -FRAME_NS, 0)), ATTEMPT
    )
    script.start()
    script.samples(1)
    script.add(
        "config",
        selection(cameras=["camera_head_left"], images=(-2 * FRAME_NS, -FRAME_NS, 0)),
        ATTEMPT,
    )
    script.samples(2)
    script.add(
        "config", selection(cameras=both, images=(-2 * FRAME_NS, -FRAME_NS, 0)), ATTEMPT
    )
    script.samples(3)
    outputs = script.run(monkeypatch, ticks=[FRAME_NS, 2 * FRAME_NS, 3 * FRAME_NS])

    value = outputs[2][0]
    assert source_times(value, "camera_head_left") == [1, 2, 3]
    assert source_times(value, "camera_ceiling") == [3, 3, 3]


def arms_only(script, value):
    for side in script.arms:
        script.add(f"arm_{side}", arm(float(value)), {"timestamp": value})
    script.add("tick")


def test_a_camera_gone_silent_is_reported_once_and_so_is_its_return(
    monkeypatch, capsys
):
    script = Script()
    script.add("config", selection(cameras=["camera_ceiling"]), ATTEMPT)
    script.start()
    script.samples(1)
    script.wait(1500)
    arms_only(script, 2)
    arms_only(script, 3)
    script.add("camera_ceiling", camera(4), {"timestamp": 4})
    script.add("tick")

    outputs = script.run(monkeypatch)
    said = capsys.readouterr().out
    assert said.count("camera_ceiling has brought no new frame for 1500 ms") == 1
    assert said.count("camera_ceiling brings frames again") == 1
    # Observations go on throughout, with its last frame while it is silent.
    assert [source_times(value, "camera_ceiling") for value, _ in outputs] == [
        [1],
        [1],
        [1],
        [4],
    ]


def test_a_camera_that_brings_nothing_is_reported_while_nothing_is_sent(
    monkeypatch, capsys
):
    script = Script()
    script.add("config", selection(cameras=["camera_ceiling"]), ATTEMPT)
    script.start()
    arms_only(script, 1)
    script.wait(1500)
    arms_only(script, 2)
    arms_only(script, 3)

    assert script.run(monkeypatch) == []
    said = capsys.readouterr().out
    assert said.count("camera_ceiling has brought no frame for 1500 ms") == 1
