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


def test_a_resume_begins_an_episode_the_arms_do_not_answer(monkeypatch):
    script = Script()
    first, second, third = attempt("0"), attempt("1"), attempt("2")
    script.add("config", selection(), first)
    script.start(timestamp=100, **first)
    script.samples(110)
    script.add("command", pa.array(["intervene"]))
    script.samples(150)  # the arms move by hand, still ready

    script.add("config", selection(), second)
    script.add("command", pa.array(["resume"]), {**second, "timestamp": 200})
    script.add("tick")  # nothing from before the Resume is shown
    script.samples(210)
    script.add("command", pa.array(["intervene"]))

    # An arm that is not ready at the Resume is waited for.
    script.add("arm_left_status", pa.array(["stopped"]))
    script.add("config", selection(), third)
    script.add("command", pa.array(["resume"]), {**third, "timestamp": 300})
    script.samples(310)
    script.add("arm_left_status", pa.array(["started"]), {"timestamp": 320})
    script.samples(330)

    outputs = script.run(monkeypatch)
    assert [
        (qpos(value), metadata["episode_attempt_id"]) for value, metadata in outputs
    ] == [
        ([[110.0] * 16], "0"),
        ([[210.0] * 16], "1"),
        ([[330.0] * 16], "2"),
    ]
    # Each Resume counts its observations from 0, as a Start does.
    assert [value.field("id").to_pylist() for value, _ in outputs] == [[0]] * 3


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
    """Dora keeps no order between outputs: their send times, datetimes, decide."""
    day = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)

    def at(us):
        return day + datetime.timedelta(microseconds=us)

    def ns(us):
        return to_ns(at(us))

    script = Script(arms=("right",))

    def samples(us):
        script.add("arm_right", arm(float(us)), {"timestamp": at(us)})
        script.add("camera_ceiling", camera(us), {"timestamp": at(us)})
        script.add("tick", None, {"timestamp": at(us)})

    config = selection(cameras=["camera_ceiling"], images=(-10_000, 0))
    script.add("config", config, attempt("a"))
    # The UI's prompt, sent after the Start, and the arm's answer come first.
    # The answer passes the Start's metadata on: its send time, 1 us earlier
    # after conversions.
    script.add(
        "task_prompt", pa.array(["pick"]), {**attempt("a"), "timestamp": at(101)}
    )
    script.add(
        "arm_right_status", pa.array(["started"]), {**attempt("a"), "timestamp": at(99)}
    )
    script.add("command", pa.array(["start"]), {**attempt("a"), "timestamp": at(100)})
    # Sent before the arm was ready, late: neither is shown, nor renames anything.
    script.add("camera_ceiling", camera(100), {"timestamp": at(100)})
    script.add("task_prompt", pa.array(["old"]), {**attempt("z"), "timestamp": at(90)})
    samples(103)
    script.add("command", pa.array(["stop"]))
    # The next Start clears the prompt: nothing is sent until its own comes.
    script.add("config", config, attempt("b"))
    script.start(**attempt("b"), timestamp=at(200))
    samples(201)
    script.add(
        "task_prompt", pa.array(["place"]), {**attempt("b"), "timestamp": at(202)}
    )
    samples(203)

    outputs = script.run(monkeypatch, times=[ns(110), ns(210)])
    assert [
        (value.field("task_prompt")[0].as_py(), metadata["episode_attempt_id"])
        for value, metadata in outputs
    ] == [("pick", "a"), ("place", "b")]
    # Rows ask for 100 and 110 us, then 200 and 210 us.
    assert [source_times(value, "camera_ceiling") for value, _ in outputs] == [
        [ns(103), ns(103)],
        [ns(201), ns(203)],
    ]
    assert rows(outputs[0][0], "states")[-1]["source_timestamp_ns"] == {
        "right": ns(103)
    }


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


def test_frames_become_the_images_the_model_reads(monkeypatch):
    """JPEG or raw: RGB, cut and resized as the config says."""
    rng = np.random.default_rng(0)

    def smooth(height, width):
        small = rng.integers(0, 256, (height // 4, width // 4, 3), dtype=np.uint8)
        return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)

    ceiling, head = jpeg(smooth(48, 64)), jpeg(smooth(8, 16))
    blue = np.zeros((16, 16, 3), dtype=np.uint8)
    blue[..., 0] = 255  # OpenCV orders blue, green, red.
    bgr, rgb = rng.integers(0, 256, (2, 48, 64, 3), dtype=np.uint8)
    resize = [
        {
            "camera": "camera_ceiling",
            "source": [64, 48],
            "crop": [5, 3, 61, 45],
            "size": [20, 14],
            "interpolation": "area",
        },
        {
            "camera": "camera_head_right",
            "source": [16, 8],
            "crop": [2, 0, 16, 8],
            "size": [7, 4],
            "interpolation": "linear",
        },
        {
            "camera": "camera_wrist_right",
            "source": [64, 48],
            "crop": [5, 3, 61, 45],
            "size": [20, 14],
            "interpolation": "area",
        },
    ]
    sent = [
        "camera_ceiling",
        "camera_head_left",
        "camera_head_right",
        "camera_side",
        "camera_wrist_left",
        "camera_wrist_right",
    ]
    decoded = []
    imdecode = observer.cv2.imdecode

    def counted(*args):
        decoded.append(1)
        return imdecode(*args)

    monkeypatch.setattr(observer.cv2, "imdecode", counted)
    script = Script()
    script.add("config", selection(cameras=sent, resize=resize), ATTEMPT)
    script.start()
    for side in script.arms:
        script.add(f"arm_{side}", arm(1.0), {"timestamp": 1})
    script.add("camera_ceiling", ceiling, {"timestamp": 1})
    # One camera as captured, another resized another way.
    script.add("camera_head_left", head, {"timestamp": 1})
    script.add("camera_head_right", head, {"timestamp": 1})
    # camera_side is a camera because it is wired as one: no list names it.
    script.add("camera_side", jpeg(blue), {"timestamp": 1})
    for name, frame, encoding in (
        ("camera_wrist_right", bgr, "bgr8"),
        ("camera_wrist_left", rgb, "rgb8"),
    ):
        raw = {"timestamp": 1, "encoding": encoding, "width": 64, "height": 48}
        script.add(name, pa.array(frame.reshape(-1)), raw)
    # Not sent: neither waited for nor decoded, whatever it brings.
    script.add("camera_back", pa.array(b"no jpeg", type=pa.uint8()), {"timestamp": 1})
    script.add("tick")

    ((value, metadata),) = script.run(monkeypatch)
    images = value.field("images").values
    assert images.type.names[1:-1] == sent

    def image(name):
        return images.field(name).to_numpy_ndarray()[0]

    def made(frame, crop, size, interpolation):
        x0, y0, x1, y1 = crop
        return cv2.resize(frame[y0:y1, x0:x1], size, interpolation=interpolation)

    def rgb_of(encoded):
        return imdecode(encoded.to_numpy(), cv2.IMREAD_COLOR_RGB)

    area, linear = cv2.INTER_AREA, cv2.INTER_LINEAR
    assert np.array_equal(
        image("camera_ceiling"), made(rgb_of(ceiling), (5, 3, 61, 45), (20, 14), area)
    )
    assert np.array_equal(image("camera_head_left"), rgb_of(head))
    assert np.array_equal(
        image("camera_head_right"), made(rgb_of(head), (2, 0, 16, 8), (7, 4), linear)
    )
    rgb_wrist = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    assert np.array_equal(
        image("camera_wrist_right"), made(rgb_wrist, (5, 3, 61, 45), (20, 14), area)
    )
    assert np.array_equal(image("camera_wrist_left"), rgb)
    red, green, blue_mean = image("camera_side").reshape(-1, 3).mean(axis=0)
    assert blue_mean > 200 and red < 50 and green < 50
    assert metadata["camera_side.encoding"] == "rgb8"
    # The cameras sent were decoded, and only they.
    assert len(decoded) == 4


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
    observer.main([])
    assert len(pools) == 1 and pools[0].shutdown_options == {"wait": True}
