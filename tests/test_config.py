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

import pytest

from dora_openarm_observer import config


def load(settings):
    return config.load({"OBSERVER": json.dumps(settings)})


@pytest.mark.parametrize("environ", [{}, {"OBSERVER": ""}, {"OBSERVER": "{}"}])
def test_defaults(environ):
    assert config.load(environ).model_dump() == {
        "history_delta_indices": [0],
        "history_hz": 30.0,
        "state_history_delta_indices": None,
        "state_history_hz": None,
        "decode_workers": 4,
        "arms": ["right", "left"],
    }


def test_reads_the_process_environment(monkeypatch):
    monkeypatch.setenv("OBSERVER", '{"decode_workers": 2}')
    assert config.load().decode_workers == 2


def test_all_keys():
    settings = load(
        {
            "history_delta_indices": [-24, -18, -12, -6, 0],
            "history_hz": 30,
            "state_history_delta_indices": [-2, -1, 0],
            "state_history_hz": 15.0,
            "decode_workers": 8,
            "arms": ["left"],
        }
    )
    assert settings.history_delta_indices == [-24, -18, -12, -6, 0]
    assert settings.history_hz == 30.0 and isinstance(settings.history_hz, float)
    assert settings.state_history_delta_indices == [-2, -1, 0]
    assert settings.state_history_hz == 15.0
    assert settings.decode_workers == 8
    assert settings.arms == ["left"]


def test_unknown_key_names_the_variable_and_key():
    with pytest.raises(config.ConfigError) as error:
        load({"policy_history_hz": 30.0})
    assert "OBSERVER" in str(error.value)
    assert "policy_history_hz: unknown key" in str(error.value)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("history_delta_indices", "-6,0"),
        ("history_delta_indices", [-0.5, 0]),
        ("history_delta_indices", ["-6", "0"]),
        ("history_hz", "30"),
        ("history_hz", None),
        ("state_history_delta_indices", "-1,0"),
        ("state_history_hz", "30"),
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
        ("history_delta_indices", [], "must end with 0"),
        ("history_delta_indices", [-6], "must end with 0"),
        ("history_delta_indices", [0, -6], "must end with 0"),
        ("history_delta_indices", [0, 1], "must end with 0"),
        ("history_delta_indices", [-6, -6, 0], "strictly increasing"),
        ("history_delta_indices", [-6, -12, 0], "strictly increasing"),
        ("state_history_delta_indices", [-1], "must end with 0"),
        ("state_history_delta_indices", [-1, -2, 0], "strictly increasing"),
        ("history_hz", 0, "greater than 0"),
        ("history_hz", -1.0, "greater than 0"),
        ("state_history_hz", 0, "greater than 0"),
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


def test_non_finite_frequency_is_rejected():
    with pytest.raises(config.ConfigError, match="history_hz"):
        config.load({"OBSERVER": '{"history_hz": NaN}'})
