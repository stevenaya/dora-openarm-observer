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

"""Tests for the OBSERVER settings."""

# ruff: noqa: D103

import json

import pyarrow as pa
import pytest

from dora_openarm_observer import config


def load(settings):
    return config.load({"OBSERVER": json.dumps(settings)})


@pytest.mark.parametrize("environ", [{}, {"OBSERVER": ""}, {"OBSERVER": "{}"}])
def test_defaults(environ):
    assert config.load(environ).model_dump() == {
        "decode_workers": 4,
        "arms": ["right", "left"],
    }


def test_reads_the_process_environment(monkeypatch):
    monkeypatch.setenv("OBSERVER", '{"decode_workers": 2}')
    assert config.load().decode_workers == 2


def test_all_keys():
    settings = load({"decode_workers": 8, "arms": ["left"]})
    assert settings.decode_workers == 8
    assert settings.arms == ["left"]


@pytest.mark.parametrize("key", ["policy_history_hz", "history_delta_indices"])
def test_unknown_key_names_the_variable_and_key(key):
    # What an observation holds is not a startup setting: the `config` input says it.
    with pytest.raises(config.ConfigError) as error:
        load({key: [0]})
    assert "OBSERVER" in str(error.value)
    assert f"{key}: unknown key" in str(error.value)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("decode_workers", 2.0),
        ("decode_workers", "4"),
        ("decode_workers", True),
        ("arms", "right,left"),
        ("arms", ["middle"]),
    ],
)
def test_bad_type(key, value):
    with pytest.raises(config.ConfigError, match=f"OBSERVER[^\\n]*:\\n  {key}"):
        load({key: value})


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("decode_workers", 0, "greater than 0"),
        ("arms", [], "once each"),
        ("arms", ["right", "right"], "once each"),
    ],
)
def test_bad_value(key, value, message):
    with pytest.raises(config.ConfigError, match=message) as error:
        load({key: value})
    assert f"  {key}" in str(error.value)


@pytest.mark.parametrize("raw", ["{", "[1]", '"text"', "30", "NaN"])
def test_not_a_json_object(raw):
    with pytest.raises(config.ConfigError, match="OBSERVER"):
        config.load({"OBSERVER": raw})


CAMERAS = ("camera_head_left", "camera_ceiling")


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


def test_config_message_selects_cameras_and_history():
    chosen = config.selection(message(), CAMERAS)
    assert chosen.cameras is None  # all of them
    assert chosen.image_history_dt_ns == [-33_333_333, 0]
    assert chosen.window_ns == 33_333_333
    assert config.selection(message(cameras=[]), CAMERAS).cameras == []
    chosen = config.selection(
        message(cameras=["camera_ceiling"], state_history_dt_ns=[-500, -100, 0]),
        CAMERAS,
    )
    assert chosen.cameras == ["camera_ceiling"] and chosen.window_ns == 33_333_333


HEAD = {
    "camera": "camera_head_left",
    "source": [1280, 720],
    "crop": [23, 0, 1257, 720],
    "size": [384, 224],
    "interpolation": "area",
}


def test_config_message_says_how_cameras_are_resized():
    chosen = config.selection(message(resize=[HEAD]), CAMERAS)
    resize = chosen.resize_by_camera["camera_head_left"]
    assert (resize.source, resize.crop, resize.size) == (
        [1280, 720],
        [23, 0, 1257, 720],
        [384, 224],
    )
    assert resize.interpolation == "area"


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"resize": [{**HEAD, "crop": [0, 0, 1281, 720]}]}, "within the 1280x720"),
        ({"resize": [{**HEAD, "interpolation": "cubic"}]}, "interpolation"),
        ({"resize": [{**HEAD, "size": [384, 224, 3]}]}, "width, height"),
        ({"resize": [HEAD, HEAD]}, "once"),
        ({"resize": [{**HEAD, "camera": "camera_floor"}]}, "not sent"),
        ({"cameras": ["camera_ceiling"], "resize": [HEAD]}, "not sent"),
    ],
)
def test_config_message_resize_is_checked(changes, match):
    with pytest.raises(config.ConfigError, match=match):
        config.selection(message(**changes), CAMERAS)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"image_history_dt_ns": []}, "must end with 0"),
        ({"image_history_dt_ns": [0, 5]}, "must end with 0"),
        ({"state_history_dt_ns": [-5, -5, 0]}, "strictly increasing"),
        ({"state_history_dt_ns": [-0.5, 0]}, "state_history_dt_ns"),
        ({"cameras": ["camera_ceiling", "camera_ceiling"]}, "once"),
        ({"cameras": ["camera_floor"]}, "camera_floor"),
        ({"history_hz": 30.0}, "history_hz: unknown key"),
    ],
)
def test_config_message_is_checked_like_a_setting(changes, match):
    with pytest.raises(config.ConfigError, match=match):
        config.selection(message(**changes), CAMERAS)
