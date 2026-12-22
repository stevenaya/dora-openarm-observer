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

"""What the observer sends, and when: the real loop on scripted events."""

# ruff: noqa: D103

from concurrent.futures import ThreadPoolExecutor
import datetime
import math

from conftest import (
    ATTEMPT,
    CAMERAS,
    CEILING_UP,
    FRAME_NS,
    Script,
    arm,
    camera,
    jpeg,
    qpos,
    rows,
    selection,
    source_times,
)
import cv2
import numpy as np
import pyarrow as pa
import pytest

import dora_openarm_observer.main as observer
from dora_openarm_observer.config import ConfigError
from dora_openarm_observer.source_time import to_ns


def attempt(name):
    return {"episode_attempt_id": name}


def test_an_observation_is_one_row_with_an_image_table_and_a_state_table(monkeypatch):
    script = Script(extras={"phase": "int64"})
    day = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)

    def frame_time(index, number):
        # dora-rs attaches the message send time to every event as a datetime.
        return day + datetime.timedelta(milliseconds=33 * index, microseconds=number)

    def ns(index, number=0):
        return math.ceil(frame_time(index, number).timestamp() * 1_000_000_000)

    identity = {"episode_attempt_id": "attempt", "episode_number": 4}
    script.add(
        "config",
        selection(images=(-FRAME_NS, 0), states=(-2 * FRAME_NS, -FRAME_NS, 0)),
        ATTEMPT,
    )
    script.start(prompt="fold the towel", **identity)
    script.add("phase", pa.array([2]))
    for index in range(3):
        for side, offset in (("right", 1), ("left", 2)):
            script.add(
                f"arm_{side}",
                arm(float(index)),
                # The arm driver's snapshot time wins over the message time.
                {
                    "timestamp": frame_time(index, 0),
                    "observation_timestamp": ns(index) + offset,
                },
            )
        for number, name in enumerate(CAMERAS):
            script.add(name, camera(index), {"timestamp": frame_time(index, number)})
        script.add("tick")

    # Each observation is taken 5 ms after the frames of its round.
    times = [ns(index) + 5_000_000 for index in range(3)]
    outputs = script.run(monkeypatch, times)
    value, metadata = outputs[-1]

    # One row; what exists once per observation is a plain field of it.
    assert len(value) == 1
    assert value.type.names == [
        "id",
        "task_prompt",
        "extras",
        "images",
        "states",
    ]
    assert value.field("id").to_pylist() == [2]
    assert value.field("task_prompt").to_pylist() == ["fold the towel"]
    assert value.field("extras").to_pylist() == [
        {"values": {"phase": 2}, "source_timestamp_ns": {"phase": 0}}
    ]

    # Images: one row per history time, oldest first, each camera with its shape;
    # every camera wired, in name order.
    images = value.field("images").values
    assert images.type.names == [
        "timestamp_ns",
        *sorted(CAMERAS),
        "source_timestamp_ns",
    ]
    # A row's time is the one it asks for; each camera shows its nearest frame.
    assert images.field("timestamp_ns").to_pylist() == [times[2] - FRAME_NS, times[2]]
    for number, name in enumerate(CAMERAS):
        column = images.field(name)
        assert column.type == pa.fixed_shape_tensor(pa.uint8(), [2, 3, 3])
        pixels = column.to_numpy_ndarray()
        assert np.abs(pixels[0].astype(int) - 1).max() <= 2  # JPEG is lossy
        assert np.abs(pixels[1].astype(int) - 2).max() <= 2
        assert images.field("source_timestamp_ns").field(name).to_pylist() == [
            ns(1, number),
            ns(2, number),
        ]

    # States: their own history; every field of the arm but the CAN counters,
    # the right arm's values followed by the left arm's.
    states = rows(value, "states")
    assert [row["timestamp_ns"] for row in states] == [
        times[2] - 2 * FRAME_NS,
        times[2] - FRAME_NS,
        times[2],
    ]
    assert [row["source_timestamp_ns"] for row in states] == [
        {"right": ns(index) + 1, "left": ns(index) + 2} for index in range(3)
    ]
    assert states[-1]["state"] == {
        "qpos": [2.0] * 16,
        "qvel": [-2.0] * 16,
        "tmos": [2] * 16,
        "motor_status": ["OK"] * 16,
    }
    assert metadata == {
        "reference_timestamp_ns": times[2],
        "episode_number": 4,
        "episode_attempt_id": "attempt",
        "state_parts": ["right", "left"],
        "state_part_sizes": [8, 8],
        "image_history_dt_ns": [-FRAME_NS, 0],
        "state_history_dt_ns": [-2 * FRAME_NS, -FRAME_NS, 0],
        **{f"{name}.encoding": "rgb8" for name in CAMERAS},
    }
    # The rows of the first observation before the episode began show its first samples.
    first = rows(outputs[0][0], "states")
    assert [row["timestamp_ns"] for row in first] == [
        times[0] - 2 * FRAME_NS,
        times[0] - FRAME_NS,
        times[0],
    ]
    assert [row["source_timestamp_ns"]["right"] for row in first] == [ns(0) + 1] * 3

    # Each input shows its sample nearest to the time a row asks for.
    script = Script()
    script.add("config", selection(images=(-100, 0), states=(-260, -40, 0)), ATTEMPT)
    script.start()
    for time in (1_000, 1_100, 1_200, 1_300):
        script.samples(time)
    value = script.run(monkeypatch, times=[1_000, 1_100, 1_200, 1_300])[-1][0]
    assert source_times(value, "camera_ceiling") == [1_200, 1_300]
    # 1040 lies nearest to 1000; 1260 nearest to 1300, the current sample.
    assert [row["timestamp_ns"] for row in rows(value, "states")] == [
        1_040,
        1_260,
        1_300,
    ]
    assert [row["source_timestamp_ns"]["left"] for row in rows(value, "states")] == [
        1_000,
        1_300,
        1_300,
    ]


@pytest.mark.parametrize("arms", [("right", "left"), ("right",)])
def test_a_start_sends_once_its_config_and_its_arms_are_there(monkeypatch, arms):
    script = Script(arms)

    def status(side, value, metadata=None):
        script.add(f"arm_{side}_status", pa.array([value]), metadata)

    script.samples(0)  # no Start, no config
    for side in arms:
        status(side, "started")  # left over from before: answers no Start
    for number, config_first in ((0, True), (1, False)):
        identity = attempt(str(number))
        t = 100 * (number + 1)  # when the Start is sent
        if config_first:
            script.add("config", selection(), identity)
        script.add("command", pa.array(["start"]), {**identity, "timestamp": t})
        script.samples(t + 1)  # the arms have not answered
        for side in arms:
            status(side, "stopped")
            status(side, "started", attempt("old"))  # an answer to another Start
        script.samples(t + 2)
        for side in arms[:-1]:
            status(side, "started", identity)
            script.samples(t + 3)
        script.samples(t + 4, tick=False)
        # The arm passes the Start's metadata on, its send time included.
        status(arms[-1], "started", {**identity, "timestamp": t})
        script.add("tick")  # samples from before the arms were ready are not used
        if not config_first:
            script.samples(t + 6)  # the config held is the previous Start's
            script.add("config", selection(), identity)
        if "left" not in arms:
            # An arm this observer is not set up for: its state is not taken.
            script.add("arm_left", arm(99.0), {"timestamp": t + 7})
        script.samples(t + 10)
        for side in arms:
            status(side, "aligned")  # still ready: the history goes on
        script.add("tick")
        script.add("command", pa.array(["intervene"]))
        script.samples(t + 20)

    outputs = script.run(monkeypatch)
    width = 8 * len(arms)
    assert [qpos(value) for value, _ in outputs] == [[[110.0] * width]] * 2 + [
        [[210.0] * width]
    ] * 2
    # Each Start counts its observations from 0.
    assert [value.field("id").to_pylist() for value, _ in outputs] == [
        [0],
        [1],
        [0],
        [1],
    ]
    assert [metadata["episode_attempt_id"] for _, metadata in outputs] == [
        "0",
        "0",
        "1",
        "1",
    ]
    value, metadata = outputs[0]
    assert metadata["state_parts"] == list(arms)
    # The cameras are those wired: the script wires no left wrist camera then.
    assert ("camera_wrist_left" in rows(value, "images")[0]) == ("left" in arms)


def test_a_task_change_renames_the_attempt_and_keeps_the_rest(monkeypatch):
    script = Script()
    script.add("config", selection(cameras=["camera_ceiling"]), ATTEMPT)
    script.start(prompt="a task")
    script.samples(1)
    script.add("task_prompt", pa.array(["another task"]), attempt("b"))
    script.samples(2)
    # An arm ready again answers the Start, not the attempt the task change began.
    script.add("arm_left_status", pa.array(["stopped"]))
    script.samples(3)
    script.add("arm_left_status", pa.array(["started"]), attempt("b"))
    script.samples(4)
    script.add("arm_left_status", pa.array(["started"]), ATTEMPT)
    script.samples(5)

    outputs = script.run(monkeypatch)
    assert [qpos(value)[0][0] for value, _ in outputs] == [1.0, 2.0, 5.0]
    assert [metadata["episode_attempt_id"] for _, metadata in outputs] == [
        "attempt",
        "b",
        "b",
    ]
    assert outputs[1][0].field("task_prompt").to_pylist() == ["another task"]
    assert all(
        list(rows(value, "images")[0])[1] == "camera_ceiling" for value, _ in outputs
    )


def test_a_value_counts_for_the_episode_it_was_sent_in(monkeypatch):
    """Dora does not keep the order of different outputs: send times decide."""
    script = Script(arms=("right",))
    script.add(
        "config", selection(cameras=["camera_ceiling"], images=(-10, 0)), attempt("a")
    )
    # The UI's prompt, sent after the Start, and the arm's answer come first.
    # The answer passes the Start's metadata on: its send time, rounded down.
    script.add("task_prompt", pa.array(["pick"]), {**attempt("a"), "timestamp": 101})
    script.add(
        "arm_right_status", pa.array(["started"]), {**attempt("a"), "timestamp": 99}
    )
    script.add("command", pa.array(["start"]), {**attempt("a"), "timestamp": 100})
    # Sent before the arm was ready, late: neither is shown, nor renames anything.
    script.add("camera_ceiling", camera(100), {"timestamp": 100})
    script.add("task_prompt", pa.array(["old"]), {**attempt("z"), "timestamp": 90})
    script.samples(103)
    script.add("command", pa.array(["stop"]))
    # The next Start clears the prompt: nothing is sent until its own comes.
    script.add(
        "config", selection(cameras=["camera_ceiling"], images=(-10, 0)), attempt("b")
    )
    script.start(**attempt("b"), timestamp=200)
    script.samples(201)
    script.add("task_prompt", pa.array(["place"]), {**attempt("b"), "timestamp": 202})
    script.samples(203)

    outputs = script.run(monkeypatch, times=[110, 210])
    assert [
        (value.field("task_prompt")[0].as_py(), metadata["episode_attempt_id"])
        for value, metadata in outputs
    ] == [("pick", "a"), ("place", "b")]
    # Rows ask for 100 and 110, then 200 and 210.
    assert [source_times(value, "camera_ceiling") for value, _ in outputs] == [
        [103, 103],
        [201, 203],
    ]


def test_send_times_given_as_datetimes_decide_the_same(monkeypatch):
    """Dora gives every message its send time as a datetime, microseconds apart."""
    day = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)

    def at(us):
        return {"timestamp": day + datetime.timedelta(microseconds=us)}

    script = Script(arms=("right",))
    script.add("config", selection(cameras=["camera_ceiling"]), {**ATTEMPT, **at(0)})
    # The prompt, sent after the Start, comes first; so does the arm's answer,
    # with the Start's send time passed on, 1 us earlier after conversions.
    script.add("task_prompt", pa.array(["pick"]), {**ATTEMPT, **at(3)})
    script.add("arm_right_status", pa.array(["started"]), {**ATTEMPT, **at(1)})
    script.add("command", pa.array(["start"]), {**ATTEMPT, **at(2)})
    # Sent before the Start, late: not this episode's prompt.
    script.add("task_prompt", pa.array(["old"]), {**ATTEMPT, **at(1)})
    script.add("arm_right", arm(1.0), at(5))
    script.add("camera_ceiling", camera(1), at(6))
    script.add("tick", None, at(7))

    ((value, metadata),) = script.run(monkeypatch, times=[to_ns(at(7)["timestamp"])])
    assert value.field("task_prompt").to_pylist() == ["pick"]
    assert source_times(value, "camera_ceiling") == [to_ns(at(6)["timestamp"])]
    assert rows(value, "states")[0]["source_timestamp_ns"] == {
        "right": to_ns(at(5)["timestamp"])
    }
    assert metadata["reference_timestamp_ns"] == to_ns(at(7)["timestamp"])


def test_extras_are_passed_on_with_their_declared_types(monkeypatch):
    """Each declared extra shows this episode's value, null until it has one."""
    script = Script(
        extras={"phase": "int64", "grip": {"mode": "string", "open": "bool"}}
    )
    script.add("config", selection(cameras=["camera_ceiling"]), ATTEMPT)
    script.add("phase", pa.array([1]), {"timestamp": 1})  # before the Start
    script.start(timestamp=2)
    script.samples(3)
    script.add("phase", pa.array([4]))
    grip = pa.array(
        [{"mode": "pinch", "open": False}],
        type=pa.struct([("mode", pa.string()), ("open", pa.bool_())]),
    )
    script.add("grip", grip, {"timestamp": 4})
    script.samples(5)
    script.start(timestamp=6)  # a new episode: nothing of the last one
    script.samples(7)

    outputs = script.run(monkeypatch)
    nothing = {"phase": None, "grip": None}
    assert [value.field("extras").to_pylist()[0] for value, _ in outputs] == [
        {"values": nothing, "source_timestamp_ns": nothing},
        {
            "values": {"phase": 4, "grip": {"mode": "pinch", "open": False}},
            # When each value was sent, like the tables' source times.
            "source_timestamp_ns": {"phase": 3, "grip": 4},
        },
        {"values": nothing, "source_timestamp_ns": nothing},
    ]
    assert len({value.field("extras").type for value, _ in outputs}) == 1


def start_without_an_attempt_id(script):
    script.add("command", pa.array(["start"]))


def an_input_that_is_neither_the_observers_nor_declared(script):
    script.add("phase_classifier_result", pa.array([{"phase": 2}]))


def an_int64_extra_sent(value):
    def events(script):
        script.extras = {"phase": "int64"}
        script.add("phase", value)

    return events


def a_camera_that_is_not_wired(script):
    script.add("config", selection(cameras=["camera_wrist_left"]))


def a_frame_of_another_size_than_its_resize(script):
    resize = [{**CEILING_UP, "source": [960, 600], "crop": [0, 0, 960, 600]}]
    script.add("config", selection(resize=resize), ATTEMPT)
    script.start()
    script.samples(1)


def a_frame(encoding, size):
    def events(script):
        script.add(
            "camera_ceiling",
            pa.array(np.zeros(size, dtype=np.uint8)),
            {"encoding": encoding, "width": 3, "height": 2},
        )

    return events


@pytest.mark.parametrize(
    ("events", "error", "match"),
    [
        (start_without_an_attempt_id, RuntimeError, "episode_attempt_id"),
        (an_input_that_is_neither_the_observers_nor_declared, ConfigError, "phase"),
        # An extra is one value of its declared type.
        (an_int64_extra_sent(pa.array(["two"])), ValueError, "got 1 of string"),
        (an_int64_extra_sent(pa.array([1, 2])), ValueError, "got 2 of int64"),
        # A camera is one that is wired: this script wires no left wrist camera.
        (a_camera_that_is_not_wired, ConfigError, "camera_wrist_left"),
        (a_frame_of_another_size_than_its_resize, ValueError, "camera_ceiling is 3x2"),
        # A frame is JPEG, or raw of the size its metadata gives.
        (a_frame("yuv420", 9), ValueError, "encoded as 'yuv420'"),
        (a_frame("bgr8", 17), ValueError, "bgr8 frame of 17 bytes as 3x2"),
    ],
)
def test_what_the_observer_cannot_work_with_stops_it(monkeypatch, events, error, match):
    script = Script(arms=("right",))
    events(script)
    with pytest.raises(error, match=match):
        script.run(monkeypatch)


def test_images_are_rgb_and_cut_and_resized_as_the_config_says(monkeypatch):
    rng = np.random.default_rng(0)
    frames = {
        name: cv2.resize(
            rng.integers(0, 256, (12, 16, 3), dtype=np.uint8),
            (64, 48),
            interpolation=cv2.INTER_CUBIC,
        )
        for name in ("camera_ceiling", "camera_head_left")
    }
    blue = np.zeros((16, 16, 3), dtype=np.uint8)
    blue[..., 0] = 255  # OpenCV encodes from blue, green, red.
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
    # camera_side is a camera because it is wired as one: no list names it.
    sent = ["camera_ceiling", "camera_head_left", "camera_side"]
    script = Script()
    script.add("config", selection(cameras=sent, resize=resize), ATTEMPT)
    script.start()
    for side in script.arms:
        script.add(f"arm_{side}", arm(1.0), {"timestamp": 1})
    for name, image in frames.items():
        script.add(name, jpeg(image), {"timestamp": 1})
    script.add("camera_side", jpeg(blue), {"timestamp": 1})
    # Not sent: neither waited for nor decoded, whatever it brings.
    script.add(
        "camera_head_right", pa.array(b"no jpeg", type=pa.uint8()), {"timestamp": 1}
    )
    script.add("tick")

    ((value, metadata),) = script.run(monkeypatch)
    images = value.field("images").values
    assert images.type.names[1:-1] == sent
    for item, algorithm in zip(resize, (cv2.INTER_AREA, cv2.INTER_LINEAR)):
        name = item["camera"]
        x0, y0, x1, y1 = item["crop"]
        decoded = cv2.imdecode(jpeg(frames[name]).to_numpy(), cv2.IMREAD_COLOR_RGB)
        expected = cv2.resize(
            decoded[y0:y1, x0:x1], tuple(item["size"]), interpolation=algorithm
        )
        assert np.array_equal(images.field(name).to_numpy_ndarray()[0], expected)
    # Not named in resize: as the camera delivered it, in RGB order.
    image = images.field("camera_side").to_numpy_ndarray()[0]
    red, green, blue = image.reshape(-1, 3).mean(axis=0)
    assert image.shape == (16, 16, 3) and blue > 200 and red < 50 and green < 50
    assert metadata["camera_side.encoding"] == "rgb8"


def test_raw_frames_are_cut_and_resized_and_made_rgb(monkeypatch):
    """A camera may send its frames raw, as the metadata says: no decoding."""
    rng = np.random.default_rng(1)
    bgr = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    rgb = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    resize = {
        "camera": "camera_ceiling",
        "source": [64, 48],
        "crop": [5, 3, 61, 45],
        "size": [20, 14],
        "interpolation": "area",
    }
    script = Script()
    sent = ["camera_ceiling", "camera_head_left"]
    script.add("config", selection(cameras=sent, resize=[resize]), ATTEMPT)
    script.start()
    for side in script.arms:
        script.add(f"arm_{side}", arm(1.0), {"timestamp": 1})
    for name, frame, encoding in (
        ("camera_ceiling", bgr, "bgr8"),
        ("camera_head_left", rgb, "rgb8"),
    ):
        script.add(
            name,
            pa.array(frame.reshape(-1)),
            {
                "timestamp": 1,
                "encoding": encoding,
                "width": frame.shape[1],
                "height": frame.shape[0],
            },
        )
    script.add("tick")

    ((value, _),) = script.run(monkeypatch)
    images = value.field("images").values
    expected = cv2.resize(
        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[3:45, 5:61],
        (20, 14),
        interpolation=cv2.INTER_AREA,
    )
    assert np.array_equal(
        images.field("camera_ceiling").to_numpy_ndarray()[0], expected
    )
    assert np.array_equal(images.field("camera_head_left").to_numpy_ndarray()[0], rgb)


def test_a_config_change_keeps_every_cameras_frames_and_makes_them_its_way(monkeypatch):
    """Frames are kept as they came: a camera sent anew, or resized, shows its own past."""
    history = (-3 * FRAME_NS, -2 * FRAME_NS, -FRAME_NS, 0)
    times = [FRAME_NS * index for index in range(1, 5)]
    script = Script()

    def config(cameras, resize=()):
        script.add(
            "config",
            selection(
                cameras=cameras, images=history, states=(-FRAME_NS, 0), resize=resize
            ),
            ATTEMPT,
        )

    config(["camera_head_left", "camera_ceiling"])
    script.start()
    script.samples(times[0])
    # The wrist camera is added; the ceiling is resized otherwise.
    config(["camera_head_left", "camera_ceiling", "camera_wrist_right"], [CEILING_UP])
    script.samples(times[1])
    # The ceiling is no longer sent ...
    config(["camera_head_left", "camera_wrist_right"])
    script.samples(times[2])
    # ... and then again, as captured.
    config(["camera_head_left", "camera_wrist_right", "camera_ceiling"])
    script.samples(times[3])
    outputs = script.run(monkeypatch, times=times)

    second, fourth = outputs[1][0], outputs[3][0]
    first_two = [times[0]] * 3 + [times[1]]
    assert source_times(second, "camera_wrist_right") == first_two
    assert source_times(second, "camera_ceiling") == first_two
    ceiling = second.field("images").values.field("camera_ceiling").to_numpy_ndarray()
    assert ceiling.shape == (4, 4, 6, 3)  # every row resized the new way
    assert [
        row["source_timestamp_ns"]["right"] for row in rows(second, "states")
    ] == times[:2]
    # The ceiling shows its frames of while it was not sent, too.
    for name in ("camera_head_left", "camera_wrist_right", "camera_ceiling"):
        assert source_times(fourth, name) == times
    ceiling = fourth.field("images").values.field("camera_ceiling").to_numpy_ndarray()
    assert ceiling.shape == (4, 2, 3, 3)  # as captured again


def frames(script, *cameras, at):
    """Add a sample of every arm and a frame of each camera named, source time ``at``."""
    for side in script.arms:
        script.add(f"arm_{side}", arm(float(at)), {"timestamp": at})
    for name in cameras:
        script.add(name, camera(at), {"timestamp": at})


def test_every_tick_sends_and_frames_send_nothing(monkeypatch):
    """Each observation shows the newest samples when its tick came, new frames or not."""
    script = Script()
    script.add(
        "config", selection(cameras=["camera_ceiling", "camera_head_left"]), ATTEMPT
    )
    script.start()
    frames(script, "camera_ceiling", "camera_head_left", at=1)  # both new: not sent
    frames(script, "camera_ceiling", "camera_head_left", at=2)  # nor now
    script.add("tick")
    frames(script, at=3)  # the arms only
    script.add("tick")
    script.add("tick")  # nothing new at all
    frames(script, "camera_ceiling", at=4)
    script.add("tick")
    outputs = script.run(monkeypatch)

    assert [
        (
            source_times(value, "camera_ceiling"),
            source_times(value, "camera_head_left"),
            qpos(value)[0][0],
        )
        for value, _ in outputs
    ] == [([2], [2], 2.0), ([2], [2], 3.0), ([2], [2], 3.0), ([4], [2], 4.0)]


def test_a_camera_without_new_frames_is_reported_once(monkeypatch, capsys):
    # Gone silent: its last frame keeps being sent; its return is reported too.
    script = Script()
    script.add("config", selection(cameras=["camera_ceiling"]), ATTEMPT)
    script.start()
    script.samples(1)
    script.wait(1500)
    script.arms_only(2)
    script.arms_only(3)
    script.add("camera_ceiling", camera(4), {"timestamp": 4})
    script.add("tick")
    outputs = script.run(monkeypatch)
    said = capsys.readouterr().out
    assert said.count("camera_ceiling has brought no new frame for 1500 ms") == 1
    assert said.count("camera_ceiling brings frames again") == 1
    assert [source_times(value, "camera_ceiling") for value, _ in outputs] == [
        [1],
        [1],
        [1],
        [4],
    ]

    # Wired, but none since the history began: nothing is sent.
    script = Script(wired={"camera_ceiling"})
    script.add("config", selection(cameras=["camera_ceiling"]), ATTEMPT)
    script.start()
    script.arms_only(1)
    script.wait(1500)
    script.arms_only(2)
    script.arms_only(3)
    assert script.run(monkeypatch) == []
    said = capsys.readouterr().out
    assert (
        said.count("camera_ceiling has brought no value for this episode in 1500") == 1
    )

    # A wired prompt that does not come for this episode: nothing is sent.
    script = Script(wired={"task_prompt"})
    script.add("config", selection(cameras=["camera_ceiling"]), ATTEMPT)
    script.start()
    script.samples(1)
    script.wait(1500)
    script.samples(2)
    assert script.run(monkeypatch) == []
    said = capsys.readouterr().out
    assert said.count("task_prompt has brought no value for this episode in 1500") == 1


def test_no_camera_sent_leaves_the_image_rows_with_their_times(monkeypatch):
    script = Script()
    script.add("config", selection(cameras=[], images=(-FRAME_NS, 0)), ATTEMPT)
    script.start()
    script.arms_only(1)
    script.arms_only(2)
    value, metadata = script.run(monkeypatch, times=[FRAME_NS, 2 * FRAME_NS])[-1]
    assert value.field("images").values.type.names == ["timestamp_ns"]
    assert [row["timestamp_ns"] for row in rows(value, "images")] == [
        FRAME_NS,
        2 * FRAME_NS,
    ]
    assert not [key for key in metadata if key.endswith(".encoding")]


def test_quit_ends_the_loop_once_the_decoders_are_done(monkeypatch):
    pools = []

    class DecodePool(ThreadPoolExecutor):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            pools.append(self)

        def shutdown(self, **kwargs):
            self.shutdown_options = kwargs
            super().shutdown(**kwargs)

    class Node:
        def node_config(self):
            return {"inputs": {"command": "ui/command"}, "outputs": ["observation"]}

        def __iter__(self):
            yield {
                "type": "INPUT",
                "id": "command",
                "value": pa.array(["quit"]),
                "metadata": {"timestamp": 1},
            }
            raise AssertionError("Observer consumed another event after quit")

    monkeypatch.setattr(observer.dora, "Node", Node)
    monkeypatch.setattr(observer, "ThreadPoolExecutor", DecodePool)
    monkeypatch.delenv("OBSERVER", raising=False)
    observer.main()
    assert len(pools) == 1 and pools[0].shutdown_options == {"wait": True}
