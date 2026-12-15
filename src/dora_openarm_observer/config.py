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

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

ENV_VAR = "OBSERVER"


class ConfigError(ValueError):
    """The settings in the environment variable are not usable."""


class ObserverConfig(BaseModel):
    """Settings of the observer node."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    # Image history rows as frame offsets, oldest first; the last must be 0.
    history_delta_indices: list[int] = [0]
    # Frequency that converts frame offsets to time.
    history_hz: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    # Independent joint-state history; None means the image rows are used.
    state_history_delta_indices: list[int] | None = None
    # None means history_hz.
    state_history_hz: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    # Persistent JPEG decode threads.
    decode_workers: int = Field(default=4, gt=0)
    arms: list[Literal["right", "left"]] = ["right", "left"]

    @field_validator("history_delta_indices", "state_history_delta_indices")
    @classmethod
    def _oldest_to_newest(cls, value):
        """Fix the row order: oldest first, the current frame last."""
        if value is None:
            return value
        if not value or value[-1] != 0:
            raise ValueError("must end with 0 (the last row is the current frame)")
        if any(later <= earlier for earlier, later in zip(value, value[1:])):
            raise ValueError("must be strictly increasing (rows are oldest to newest)")
        return value

    @field_validator("arms")
    @classmethod
    def _distinct_arms(cls, value):
        if not value or len(set(value)) != len(value):
            raise ValueError("must list 'right' and/or 'left' once each")
        return value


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
