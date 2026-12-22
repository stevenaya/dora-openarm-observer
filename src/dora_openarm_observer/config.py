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

"""Observer settings, read from the ``OBSERVER`` environment variable."""

import json
import os
from typing import Literal

import pyarrow as pa

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

ENV_VAR = "OBSERVER"

# The inputs the observer has of its own; an extra may not take one of these
# names, nor one that starts like an arm's or a camera's.
OWN_INPUTS = ("tick", "config", "command", "task_prompt")
OWN_PREFIXES = ("arm_", "camera_")

# The types an extra, or a field of an extra, may have.
SimpleType = Literal["bool", "int64", "float64", "string"]
ARROW_TYPES = {
    "bool": pa.bool_(),
    "int64": pa.int64(),
    "float64": pa.float64(),
    "string": pa.string(),
}


class ConfigError(ValueError):
    """The settings in the environment variable are not usable."""


class ObserverConfig(BaseModel):
    """Startup settings of the observer node.

    What goes into an observation is not a startup setting: the policy node
    says it with the `config` input (see `Selection`).
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    # Persistent threads that make the images.
    decode_workers: int = Field(default=4, gt=0)
    arms: list[Literal["right", "left"]] = ["right", "left"]
    # Inputs passed on as they come, each named by its input: a simple value,
    # or a struct of simple values.
    extras: dict[str, SimpleType | dict[str, SimpleType]] = {}
    # The region of a camera's frames the model reads, x0, y0, x1, y1 in
    # pixels; the model's resize counts from it. A camera without: all of it.
    regions: dict[str, list[int]] = {}

    @field_validator("arms")
    @classmethod
    def _distinct_arms(cls, value):
        if not value or len(set(value)) != len(value):
            raise ValueError("must list 'right' and/or 'left' once each")
        return value

    @field_validator("extras")
    @classmethod
    def _extra_names(cls, value):
        for name, kind in value.items():
            if name in OWN_INPUTS or name.startswith(OWN_PREFIXES):
                raise ValueError(f"{name!r} is an input of the observer's own")
            if isinstance(kind, dict) and not kind:
                raise ValueError(f"{name!r} must have at least one field")
        return value

    @field_validator("regions")
    @classmethod
    def _camera_regions(cls, value):
        for name, region in value.items():
            if not name.startswith("camera_"):
                raise ValueError(f"{name!r} is no camera input, named camera_...")
            if len(region) != 4:
                raise ValueError(f"{name!r} must be [x0, y0, x1, y1]")
            x0, y0, x1, y1 = region
            if not (0 <= x0 < x1 and 0 <= y0 < y1):
                raise ValueError(f"{name!r} must have 0 <= x0 < x1 and 0 <= y0 < y1")
        return value

    @property
    def extra_types(self):
        """Extra name -> the Arrow type of its one value."""
        return {
            name: ARROW_TYPES[kind]
            if isinstance(kind, str)
            else pa.struct([(field, ARROW_TYPES[item]) for field, item in kind.items()])
            for name, kind in self.extras.items()
        }


class Resize(BaseModel):
    """How one camera's images are cut and resized before they are sent.

    Every frame must be ``source`` pixels (width, height); ``crop`` (x0, y0, x1,
    y1 in source pixels) is cut out and resized to ``size`` (width, height) with
    OpenCV's INTER_AREA (``"area"``) or INTER_LINEAR (``"linear"``).
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    camera: str
    source: list[int]
    crop: list[int]
    size: list[int]
    interpolation: Literal["area", "linear"]

    @model_validator(mode="after")
    def _box_within_source(self):
        if len(self.source) != 2 or len(self.size) != 2 or len(self.crop) != 4:
            raise ValueError(
                "source and size must be [width, height], crop [x0, y0, x1, y1]"
            )
        (width, height), (x0, y0, x1, y1) = self.source, self.crop
        if min(width, height, *self.size) < 1:
            raise ValueError("source and size must be positive")
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(
                f"crop {self.crop} must lie within the {width}x{height} source"
            )
        return self


class Selection(BaseModel):
    """What an observation holds, as the `config` input says it.

    Always the complete selection: a later message replaces the earlier one.
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    # Cameras to send: None all of them, [] none.
    cameras: list[str] | None
    # When each row is taken, in nanoseconds relative to the observation:
    # oldest first, the last is 0 (the current sample).
    image_history_dt_ns: list[int]
    state_history_dt_ns: list[int]
    # The cameras whose images are cut and resized; the others are sent as captured.
    resize: list[Resize]

    @field_validator("image_history_dt_ns", "state_history_dt_ns")
    @classmethod
    def _oldest_to_newest(cls, value):
        if not value or value[-1] != 0:
            raise ValueError("must end with 0 (the last row is the current sample)")
        if any(later <= earlier for earlier, later in zip(value, value[1:])):
            raise ValueError("must be strictly increasing (rows are oldest to newest)")
        return value

    @field_validator("cameras")
    @classmethod
    def _distinct_cameras(cls, value):
        if value is not None and len(set(value)) != len(value):
            raise ValueError("must name each camera once")
        return value

    @field_validator("resize")
    @classmethod
    def _one_resize_per_camera(cls, value):
        cameras = [item.camera for item in value]
        if len(set(cameras)) != len(cameras):
            raise ValueError("must name each camera once")
        return value

    @property
    def resize_by_camera(self):
        """Camera name -> its Resize."""
        return {item.camera: item for item in self.resize}

    @property
    def window_ns(self):
        """How far back the oldest row lies."""
        return -min(self.image_history_dt_ns[0], self.state_history_dt_ns[0])


def selection(value, available):
    """Read one `config` message: a length-one struct of exactly the Selection keys.

    `available` names the cameras this observer has. Anything else is an
    error: the message comes from the policy node, not from a person.
    """
    try:
        (data,) = value.to_pylist()
        chosen = Selection.model_validate(data)
    except ValidationError as error:
        raise ConfigError(f"Invalid config message:\n{_describe(error)}") from None
    except (AttributeError, TypeError, ValueError) as error:
        raise ConfigError(f"Invalid config message: {error}") from None
    unknown = sorted(set(chosen.cameras or ()) - set(available))
    if unknown:
        raise ConfigError(
            f"Invalid config message: cameras {unknown} are not among {list(available)}"
        )
    sent = available if chosen.cameras is None else chosen.cameras
    unsent = sorted(set(chosen.resize_by_camera) - set(sent))
    if unsent:
        raise ConfigError(
            f"Invalid config message: resize names cameras {unsent} that are not sent"
        )
    return chosen


def _describe(error):
    lines = []
    for item in error.errors():
        key = ".".join(str(part) for part in item["loc"])
        if item["type"] == "extra_forbidden":
            lines.append(f"  {key}: unknown key")
        elif item["type"] == "missing":
            lines.append(f"  {key}: required key is missing")
        else:
            lines.append(f"  {key}: {item['msg']} (got {item['input']!r})")
    return "\n".join(lines)


def load(environ=None):
    """Read and validate the settings; unset or empty means all defaults."""
    raw = (os.environ if environ is None else environ).get(ENV_VAR, "")
    if not raw.strip():
        data = {}
    else:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ConfigError(
                f"Environment variable {ENV_VAR} is not valid JSON: {error}"
            ) from None
        if not isinstance(data, dict):
            raise ConfigError(
                f"Environment variable {ENV_VAR} must hold a JSON object, "
                f"got {type(data).__name__}"
            )
    try:
        return ObserverConfig.model_validate(data)
    except ValidationError as error:
        raise ConfigError(
            f"Invalid settings in environment variable {ENV_VAR}:\n{_describe(error)}"
        ) from None
