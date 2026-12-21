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

"""The cameras: which are taken, how their images are made, their history, their silence."""

# ruff: noqa: D103

from conftest import (
    ATTEMPT,
    CEILING_UP,
    FRAME_NS,
    Script,
    arm,
    camera,
    jpeg,
    qpos,
    selection,
    sent_cameras,
    source_times,
)
import cv2
import numpy as np
import pyarrow as pa
import pytest


def test_images_are_sent_in_rgb_channel_order(monkeypatch):
    script = Script()
    script.add("config", selection(cameras=["camera_ceiling"]), ATTEMPT)
    script.start()
    script.samples(1, tick=False)
    blue = np.zeros((16, 16, 3), dtype=np.uint8)
    blue[..., 0] = 255  # OpenCV encodes from blue, green, red.
    script.add("camera_ceiling", jpeg(blue), {"timestamp": 2})
    script.add("tick")

    ((value, metadata),) = script.run(monkeypatch)
    image = value.field("images").values.field("camera_ceiling").to_numpy_ndarray()
    red, green, blue = image[0].reshape(-1, 3).mean(axis=0)
    assert blue > 200 and red < 50 and green < 50
    assert metadata["camera_ceiling.encoding"] == "rgb8"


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
        assert np.array_equal(images.field(name).to_numpy_ndarray()[0], expected)
    # Not named: sent as the camera delivered it.
    assert images.field("camera_wrist_right").to_numpy_ndarray()[0].shape == (2, 3, 3)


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

    ((value, _),) = script.run(monkeypatch)
    assert sent_cameras(value) == ["camera_ceiling"]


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
    # The rows keep the times of their snapshots and the head camera its history;
    # the ceiling has only the second image.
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
    history = (-2 * FRAME_NS, -FRAME_NS, 0)
    script = Script()
    script.add("config", selection(cameras=both, images=history), ATTEMPT)
    script.start()
    script.samples(1)
    script.add(
        "config", selection(cameras=["camera_head_left"], images=history), ATTEMPT
    )
    script.samples(2)
    script.add("config", selection(cameras=both, images=history), ATTEMPT)
    script.samples(3)
    outputs = script.run(monkeypatch, ticks=[FRAME_NS, 2 * FRAME_NS, 3 * FRAME_NS])

    value = outputs[2][0]
    assert source_times(value, "camera_head_left") == [1, 2, 3]
    assert source_times(value, "camera_ceiling") == [3, 3, 3]


def test_a_camera_gone_silent_is_reported_once_and_so_is_its_return(
    monkeypatch, capsys
):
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
    script.arms_only(1)
    script.wait(1500)
    script.arms_only(2)
    script.arms_only(3)

    assert script.run(monkeypatch) == []
    said = capsys.readouterr().out
    assert said.count("camera_ceiling has brought no frame for 1500 ms") == 1
