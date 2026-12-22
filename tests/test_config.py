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

"""The startup settings and the `config` message."""

# ruff: noqa: D103

import pyarrow as pa
import pytest
import yaml

from dora_openarm_observer import config
from dora_openarm_observer import main as observer
from dora_openarm_observer.settings import load


def given(monkeypatch, tmp_path, own=None, env=None):
    """Give the observer ``own`` as its experiment section (None for no file) and ``env``."""
    monkeypatch.setenv("DORA_NODE_CONFIG", "node_id: observer\n")
    if own is not None:
        path = tmp_path / "experiment.yaml"
        path.write_text(yaml.safe_dump({"nodes": {"observer": own}}))
        monkeypatch.setenv("OPENARM_CONFIG", str(path))
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)


def settings(monkeypatch, tmp_path, own=None, args=(), env=None):
    """Read the observer's settings as given."""
    given(monkeypatch, tmp_path, own, env)
    return load(config.ObserverConfig, list(args))


def test_settings_from_arguments_then_variables_then_the_experiment_file(
    monkeypatch, tmp_path
):
    assert settings(monkeypatch, tmp_path).model_dump() == {
        "decode_workers": 4,
        "arms": ["right", "left"],
        "extras": {},
        "regions": {},
    }
    extras = {"phase": "int64", "grip": {"mode": "string", "open": "bool"}}
    given = settings(
        monkeypatch,
        tmp_path,
        own={"decode_workers": 2, "arms": ["left"], "extras": extras},
        args=["--decode-workers", "8"],
        env={
            "OBSERVER_DECODE_WORKERS": "6",
            "OBSERVER_REGIONS": '{"camera_head": [0, 0, 2, 2]}',
        },
    )
    assert (given.decode_workers, given.arms) == (8, ["left"])
    assert given.regions == {"camera_head": [0, 0, 2, 2]}
    assert given.extra_types == {
        "phase": pa.int64(),
        "grip": pa.struct([("mode", pa.string()), ("open", pa.bool_())]),
    }


@pytest.mark.parametrize(
    "own, match",
    [
        # What an observation holds is the config message's, not a setting.
        ({"history_delta_indices": [0]}, "history_delta_indices: unknown setting"),
        ({"decode_workers": "four"}, "decode_workers"),
        # An extra is one simple value, or one level of them, and not an own input.
        ({"extras": {"phase": "int32"}}, "extras.phase"),
        ({"extras": {"grip": {"hand": {"open": "bool"}}}}, "extras.grip"),
        ({"extras": {"grip": {}}}, "at least one field"),
        ({"extras": {"task_prompt": "string"}}, "input of the observer's own"),
        ({"extras": {"camera_extra": "string"}}, "input of the observer's own"),
        # A region is x0 < x1, y0 < y1, of a camera input.
        ({"regions": {"head": [0, 0, 2, 2]}}, "no camera input"),
        ({"regions": {"camera_head": [0, 0, 2]}}, "x0, y0, x1, y1"),
        ({"regions": {"camera_head": [2, 0, 2, 2]}}, "x0 < x1"),
    ],
)
def test_a_bad_setting_ends_the_observer_with_its_error_alone(
    monkeypatch, tmp_path, own, match
):
    given(monkeypatch, tmp_path, own)
    with pytest.raises(SystemExit, match=match):
        observer.main([])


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


def test_the_config_message_is_read_and_a_bad_one_refused():
    chosen = config.selection(message(), CAMERAS)
    assert chosen.cameras is None  # all of them
    assert chosen.image_history_dt_ns == [-33_333_333, 0]
    # Samples are kept as far back as the older of the two histories reaches.
    chosen = config.selection(message(state_history_dt_ns=[-500_000_000, 0]), CAMERAS)
    assert chosen.window_ns == 500_000_000
    chosen = config.selection(message(resize=[HEAD]), CAMERAS)
    assert chosen.resize_by_camera["camera_head_left"].crop == [23, 0, 1257, 720]
    for changes, match in (
        # Rows run oldest to newest and the last is the current sample.
        ({"image_history_dt_ns": [0, 5]}, "must end with 0"),
        ({"cameras": ["camera_floor"]}, "camera_floor"),
        # A resize lies within its frame and is for a camera that is sent.
        ({"resize": [{**HEAD, "crop": [0, 0, 1281, 720]}]}, "within the 1280x720"),
        ({"cameras": ["camera_ceiling"], "resize": [HEAD]}, "not sent"),
    ):
        with pytest.raises(config.ConfigError, match=match):
            config.selection(message(**changes), CAMERAS)
