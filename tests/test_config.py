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

"""The startup settings (OBSERVER) and the `config` message."""

# ruff: noqa: D103

import json

import pyarrow as pa
import pytest

from dora_openarm_observer import config


def load(settings):
    return config.load({"OBSERVER": json.dumps(settings)})


def test_settings_default_unless_given():
    for environ in ({}, {"OBSERVER": ""}, {"OBSERVER": "{}"}):
        assert config.load(environ).model_dump() == {
            "decode_workers": 4,
            "arms": ["right", "left"],
        }
    settings = load({"decode_workers": 8, "arms": ["left"]})
    assert (settings.decode_workers, settings.arms) == (8, ["left"])


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        # What an observation holds is the config message's, not a setting.
        ('{"history_delta_indices": [0]}', "history_delta_indices: unknown key"),
        ('{"decode_workers": "4"}', "decode_workers"),
        ('{"decode_workers": 0}', "decode_workers"),
        ('{"arms": ["right", "right"]}', "arms"),
        ("[1]", "JSON object"),
    ],
)
def test_a_bad_setting_stops_the_observer_before_it_runs(raw, match):
    with pytest.raises(config.ConfigError, match=match) as error:
        config.load({"OBSERVER": raw})
    assert "OBSERVER" in str(error.value)


CAMERAS = ("camera_head_left", "camera_ceiling")
HEAD = {
    "camera": "camera_head_left",
    "source": [1280, 720],
    "crop": [23, 0, 1257, 720],
    "size": [384, 224],
    "interpolation": "area",
}


def message(**changes):
    return pa.array(
        [
            {
                "cameras": None,
                "image_history_dt_ns": [-33_333_333, 0],
                "state_history_dt_ns": [0],
                "resize": [],
                **changes,
            }
        ]
    )


def test_the_config_message_selects_cameras_history_and_resizing():
    chosen = config.selection(message(), CAMERAS)
    assert chosen.cameras is None  # all of them
    assert chosen.image_history_dt_ns == [-33_333_333, 0]
    assert config.selection(message(cameras=[]), CAMERAS).cameras == []
    # Snapshots are kept as far back as the older of the two histories reaches.
    chosen = config.selection(message(state_history_dt_ns=[-500_000_000, 0]), CAMERAS)
    assert chosen.window_ns == 500_000_000
    chosen = config.selection(message(resize=[HEAD]), CAMERAS)
    assert chosen.resize_by_camera["camera_head_left"].crop == [23, 0, 1257, 720]


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        # Rows run oldest to newest and the last is the current sample.
        ({"image_history_dt_ns": [0, 5]}, "must end with 0"),
        ({"state_history_dt_ns": [-5, -5, 0]}, "strictly increasing"),
        # Only cameras this observer has, each once.
        ({"cameras": ["camera_floor"]}, "camera_floor"),
        ({"cameras": ["camera_ceiling", "camera_ceiling"]}, "once"),
        # A resize lies within its frame and is for a camera that is sent.
        ({"resize": [{**HEAD, "crop": [0, 0, 1281, 720]}]}, "within the 1280x720"),
        ({"resize": [{**HEAD, "interpolation": "cubic"}]}, "interpolation"),
        ({"cameras": ["camera_ceiling"], "resize": [HEAD]}, "not sent"),
        ({"history_hz": 30.0}, "history_hz: unknown key"),
    ],
)
def test_a_bad_config_message_is_refused(changes, match):
    with pytest.raises(config.ConfigError, match=match):
        config.selection(message(**changes), CAMERAS)
