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

"""Dora node that keeps the arms' and cameras' recent samples and sends observations.

An observation goes out as soon as every camera sent has a new frame, or on
the tick when none has; each of its rows shows every input's sample nearest
to the time the row asks for.
"""

from bisect import bisect_left, insort
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import cv2
import dora
import numpy as np
import pyarrow as pa
import time

from . import config
from .memory import keep_freed_memory
from .source_time import SourceTime


START_COMMANDS = {"start"}
STOP_COMMANDS = {"stop", "intervene", "quit"}
READY_STATUSES = {"started", "aligned"}
CAMERA_ORDER = (
    "camera_wrist_right",
    "camera_wrist_left",
    "camera_head_left",
    "camera_head_right",
    "camera_ceiling",
)
ARMS = ("right", "left")
INTERPOLATION = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR}
# Samples are kept this much longer than the oldest row asked for.
_WINDOW_MARGIN_NS = 100_000_000
# A camera sent that brings no new frame for this long is reported, once.
CAMERA_SILENCE_NS = 1_000_000_000


@dataclass
class _Sample:
    """One message of an input, as it came, and what has been made of it."""

    value: pa.Array
    # When it was taken, in ns (see source_time.py).
    source_timestamp: int
    # A camera's image as sent, once decoded, and the resize it was made with.
    image: np.ndarray | None = None
    made_with: object = None
    # A decode started when the frame came: the resize and its future.
    decoding: tuple | None = None
    # An arm's state fields, once read.
    state: dict | None = None


def _inputs(arms):
    """Name the inputs sampled: each arm's state, its wrist camera, the shared cameras."""
    absent = {f"camera_wrist_{side}" for side in ARMS if side not in arms}
    return (
        *(f"arm_{side}" for side in ARMS if side in arms),
        *(name for name in CAMERA_ORDER if name not in absent),
    )


def _arm_state(value):
    """Return every field of one arm's state but the CAN counters.

    The state is the canonical length-one OpenArm payload: a struct of lists
    with at least `qpos: list<float32>`.
    """
    if not isinstance(value, pa.StructArray) or len(value) != 1:
        raise ValueError("Arm state must be a length-one struct with qpos")
    names = [field.name for field in value.type if field.name != "bus"]
    if "qpos" not in names or value.type.field("qpos").type != pa.list_(pa.float32()):
        raise ValueError("Arm state qpos must be list<float32>")
    state = {}
    for name in names:
        item = value.field(name)[0]
        if not isinstance(item, pa.ListScalar) or not item.is_valid:
            raise ValueError(f"Arm state {name} must be a list and cannot be null")
        state[name] = item.values
    return state


def _decode_camera(name, encoded, resize):
    """Decode one JPEG frame to RGB `[height, width, 3]` uint8; cut and resize it if asked."""
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR_RGB)
    if image is None:
        raise ValueError(f"Failed to decode JPEG camera observation {name}")
    if resize is None:
        return image
    height, width = image.shape[:2]
    if [width, height] != resize.source:
        raise ValueError(
            f"{name} is {width}x{height}; the model's resize is for "
            f"{resize.source[0]}x{resize.source[1]} frames"
        )
    x0, y0, x1, y1 = resize.crop
    return cv2.resize(
        image[y0:y1, x0:x1],
        tuple(resize.size),
        interpolation=INTERPOLATION[resize.interpolation],
    )


def _keep(samples, sample, keep_ns):
    """Add ``sample`` in source-time order; drop those too old to be asked for, but the newest."""
    if samples and sample.source_timestamp < samples[-1].source_timestamp:
        insort(samples, sample, key=lambda item: item.source_timestamp)
    else:
        samples.append(sample)
    newest = samples[-1].source_timestamp
    while len(samples) > 1 and samples[0].source_timestamp < newest - keep_ns:
        samples.popleft()


def _nearest(samples, targets):
    """For each target time, the sample whose source time is nearest to it.

    Before the first sample, that is the first: the rows before the history
    began show its first sample.
    """
    times = [sample.source_timestamp for sample in samples]
    chosen = []
    for target in targets:
        index = bisect_left(times, target)
        candidates = [i for i in (index - 1, index) if 0 <= i < len(times)]
        chosen.append(samples[min(candidates, key=lambda i: abs(times[i] - target))])
    return chosen


def _table(rows):
    """Wrap rows as the single value of a list column."""
    return pa.ListArray.from_arrays(pa.array([0, len(rows)], type=pa.int32()), rows)


def _source_times(chosen):
    """Per-row source times as one struct of int64 per stream."""
    return pa.StructArray.from_arrays(
        [
            pa.array([sample.source_timestamp for sample in samples], type=pa.int64())
            for samples in chosen.values()
        ],
        names=list(chosen),
    )


def _make_images(chosen, resize, decode_pool):
    """Give every chosen frame its image, made with the camera's current resize.

    A decode started when the frame came is waited for; a frame not decoded
    yet, or decoded for another resize, is decoded now, all in parallel.
    """
    todo = {}
    for name, samples in chosen.items():
        for sample in samples:
            if sample.decoding is not None:
                made_with, future = sample.decoding
                sample.decoding = None
                if made_with == resize.get(name):
                    sample.image, sample.made_with = future.result(), made_with
            if sample.image is None or sample.made_with != resize.get(name):
                todo[id(sample)] = (name, sample)
    started = [
        (
            sample,
            resize.get(name),
            decode_pool.submit(
                _decode_camera, name, sample.value.to_numpy(), resize.get(name)
            ),
        )
        for name, sample in todo.values()
    ]
    for sample, made_with, future in started:
        sample.image, sample.made_with = future.result(), made_with


def _images_table(buffers, targets, cameras, resize, decode_pool):
    """Rows of `{timestamp_ns, <camera>..., source_timestamp_ns}`, oldest first.

    A row's `timestamp_ns` is the time it asks for; each camera shows its frame
    nearest to that time. A frame is decoded, cut and resized once, mostly as
    soon as it came, and kept with the sample. Each camera column is a
    fixed-shape tensor `[height, width, 3]` uint8.
    """
    chosen = {name: _nearest(buffers[name], targets) for name in cameras}
    _make_images(chosen, resize, decode_pool)
    arrays = [pa.array(targets, type=pa.int64())]
    names = ["timestamp_ns"]
    for name, samples in chosen.items():
        images = np.stack([sample.image for sample in samples])
        arrays.append(pa.FixedShapeTensorArray.from_numpy_ndarray(images))
        names.append(name)
    if cameras:
        arrays.append(_source_times(chosen))
        names.append("source_timestamp_ns")
    return _table(pa.StructArray.from_arrays(arrays, names))


def _states_table(buffers, targets, arms):
    """Rows of `{timestamp_ns, state, source_timestamp_ns}`, oldest first, and the parts.

    Each arm gives its sample nearest to the row's time. `state` has the arm's
    own fields, each a list with the right arm's values followed by the left
    arm's.
    """
    chosen = {side: _nearest(buffers[f"arm_{side}"], targets) for side in arms}
    for samples in chosen.values():
        for sample in samples:
            if sample.state is None:
                sample.state = _arm_state(sample.value)
    fields = list(chosen[arms[0]][-1].state)
    if any(list(samples[-1].state) != fields for samples in chosen.values()):
        raise ValueError("The arms report different state fields")
    columns = []
    for field in fields:
        values = [
            pa.concat_arrays([chosen[side][row].state[field] for side in arms])
            for row in range(len(targets))
        ]
        offsets = np.cumsum([0] + [len(value) for value in values], dtype=np.int32)
        columns.append(
            pa.ListArray.from_arrays(pa.array(offsets), pa.concat_arrays(values))
        )
    parts = {side: len(chosen[side][-1].state["qpos"]) for side in arms}
    table = _table(
        pa.StructArray.from_arrays(
            [
                pa.array(targets, type=pa.int64()),
                pa.StructArray.from_arrays(columns, fields),
                _source_times(chosen),
            ],
            ["timestamp_ns", "state", "source_timestamp_ns"],
        )
    )
    return table, parts


def _build_output(buffers, timestamp, chosen, cameras, arms, decode_pool, extra):
    """Assemble one observation at ``timestamp``: its single-row value and its metadata.

    `extra` holds the fields that exist once per observation (`id`,
    `task_prompt`, `phase_classifier_result`), each a length-one array.
    """
    images = _images_table(
        buffers,
        [timestamp + dt for dt in chosen.image_history_dt_ns],
        cameras,
        chosen.resize_by_camera,
        decode_pool,
    )
    states, parts = _states_table(
        buffers, [timestamp + dt for dt in chosen.state_history_dt_ns], arms
    )
    value = pa.StructArray.from_arrays(
        [*extra.values(), images, states], [*extra, "images", "states"]
    )
    metadata = {
        "timestamp": timestamp,
        "state_parts": list(parts),
        "state_part_sizes": list(parts.values()),
        "image_history_dt_ns": list(chosen.image_history_dt_ns),
        "state_history_dt_ns": list(chosen.state_history_dt_ns),
    }
    for name in cameras:
        metadata[f"{name}.encoding"] = "rgb8"
    return value, metadata


def main():
    """Keep the arms' and cameras' recent samples and send observations."""
    settings = config.load()
    keep_freed_memory()
    configured = tuple(side for side in ARMS if side in settings.arms)
    node = dora.Node()
    source_time = SourceTime()
    cv2.setNumThreads(1)
    decode_pool = ThreadPoolExecutor(
        max_workers=settings.decode_workers,
        thread_name_prefix="observer-jpeg",
    )

    # The recent samples of every input, oldest first.
    buffers = {name: deque() for name in _inputs(configured)}
    available = tuple(name for name in CAMERA_ORDER if name in buffers)
    arm_inputs = tuple(f"arm_{side}" for side in configured)

    # What to send, from the `config` input, and the attempt it was sent for.
    # Nothing is sent unless that is the attempt the last Start named.
    chosen = chosen_attempt_id = None
    # The episode: its Start, its arms, and what is sent along.
    started_attempt_id = None
    episode_active = False
    episode_number = 0
    episode_attempt_id = None
    arm_status = dict.fromkeys(f"arm_{side}_status" for side in configured)
    last_phase_classifier_result = None
    last_task_prompt = None

    # The number of the next observation; the newest frame of each camera
    # when the last one was sent; whether new frames sent one since the last tick.
    observation_id = 0
    shown = {}
    sent_since_tick = False

    # When each camera last brought a frame (monotonic clock), and the cameras
    # reported as silent until they bring one again.
    heard = {}
    silent = set()

    def sent_cameras():
        """Name the cameras the observations of the selection held show."""
        return available if chosen.cameras is None else tuple(chosen.cameras)

    def restart():
        """Forget what was sampled: the next observation is the first of its history."""
        nonlocal observation_id
        for samples in buffers.values():
            samples.clear()
        shown.clear()
        observation_id = 0
        # A new sample is expected from now on.
        heard.update(dict.fromkeys(buffers, time.monotonic_ns()))
        silent.clear()

    def keep(name, sample):
        """Keep one input's sample, as far back as the selection's history asks."""
        window = 0 if chosen is None else chosen.window_ns
        _keep(buffers[name], sample, window + _WINDOW_MARGIN_NS)

    def may_send():
        """Whether this episode's selection is held and every arm has answered its Start."""
        return (
            chosen is not None
            and chosen_attempt_id == started_attempt_id
            and episode_active
            and all(status in READY_STATUSES for status in arm_status.values())
        )

    def has_samples():
        """Whether both arms and every camera sent have a sample taken since the last clear."""
        return all(buffers[name] for name in (*arm_inputs, *sent_cameras()))

    def report_silent_cameras():
        """Warn once about each camera sent that has brought no frame for a while."""
        now = time.monotonic_ns()
        for name in sent_cameras():
            quiet_ms = (now - heard.get(name, now)) // 1_000_000
            if name in silent or quiet_ms * 1_000_000 < CAMERA_SILENCE_NS:
                continue
            silent.add(name)
            if not buffers[name]:
                print(
                    f"WARNING: {name} has brought no frame for {quiet_ms} ms; "
                    "no observation is sent until it does",
                    flush=True,
                )
            else:
                print(
                    f"WARNING: {name} has brought no new frame for {quiet_ms} ms; "
                    "its last frame is sent again",
                    flush=True,
                )

    def send_observation():
        """Build one observation from the samples kept and send it."""
        nonlocal observation_id
        # The observation's time: taken before decoding, so that what follows
        # counts as delay after it. Each row asks for this time plus its
        # offset; every input shows its sample nearest to that.
        timestamp = time.time_ns()
        phase = last_phase_classifier_result
        if phase is not None and len(phase) != 1:
            raise ValueError("Phase classifier result must contain exactly one row")
        output, metadata = _build_output(
            buffers,
            timestamp,
            chosen,
            sent_cameras(),
            configured,
            decode_pool,
            {
                "id": pa.array([observation_id], type=pa.int64()),
                "task_prompt": pa.array([last_task_prompt], type=pa.string()),
                "phase_classifier_result": pa.nulls(1) if phase is None else phase,
            },
        )
        metadata["episode_number"] = episode_number
        metadata["episode_attempt_id"] = episode_attempt_id
        node.send_output("observation", output, metadata)
        observation_id += 1
        # Every camera's newest frame counts as seen, sent or not: one sent
        # again later has to bring a new frame to count as having one.
        for name in available:
            if buffers[name]:
                shown[name] = buffers[name][-1].source_timestamp

    try:
        for event in node:
            if event["type"] == "STOP":
                break
            if event["type"] != "INPUT":
                continue
            event_id = event["id"]

            if event_id == "tick":
                # Nothing is sent without the selection for this episode,
                # outside an episode, or before every arm is ready.
                if not may_send():
                    continue
                report_silent_cameras()
                if sent_since_tick:
                    # New frames sent one since the last tick.
                    sent_since_tick = False
                elif has_samples():
                    send_observation()

            elif event_id == "config":
                # Takes effect with the next observation. Every camera's frames
                # are kept as they came, so a camera newly sent, or cut and
                # resized otherwise, shows its own past frames, made the new way.
                chosen = config.selection(event["value"], available)
                chosen_attempt_id = event["metadata"].get("episode_attempt_id")

            elif event_id == "command":
                command = event["value"][0].as_py()
                if command in START_COMMANDS:
                    episode_attempt_id = event["metadata"].get("episode_attempt_id")
                    if (
                        not isinstance(episode_attempt_id, str)
                        or not episode_attempt_id
                    ):
                        raise RuntimeError(
                            "A start command needs episode_attempt_id in its metadata"
                        )
                    episode_active = True
                    arm_status = dict.fromkeys(arm_status)
                    episode_number = int(
                        event["metadata"].get("episode_number", episode_number)
                    )
                    # A task change gives the observations another attempt id
                    # without a Start; the selection stays that of this Start.
                    started_attempt_id = episode_attempt_id
                    restart()
                elif command in STOP_COMMANDS:
                    episode_active = False
                    restart()
                    if command == "quit":
                        break

            elif event_id in arm_status:
                status = event["value"][0].as_py()
                if (
                    status in READY_STATUSES
                    and arm_status[event_id] not in READY_STATUSES
                    and episode_active
                    and event["metadata"].get("episode_attempt_id")
                    != started_attempt_id
                ):
                    # The arm answers a Start with that command's metadata;
                    # this answers another one.
                    continue
                was_ready = all(
                    value in READY_STATUSES for value in arm_status.values()
                )
                arm_status[event_id] = status
                if not was_ready and all(
                    value in READY_STATUSES for value in arm_status.values()
                ):
                    # Start with fresh images and state, not samples from the
                    # startup trajectory.
                    restart()

            elif event_id == "phase_classifier_result":
                last_phase_classifier_result = event["value"]

            elif event_id == "task_prompt":
                last_task_prompt = event["value"][0].as_py()
                episode_number = int(
                    event["metadata"].get("episode_number", episode_number)
                )
                episode_attempt_id = event["metadata"].get(
                    "episode_attempt_id", episode_attempt_id
                )

            elif event_id not in buffers:
                # A sample of an arm this observer is not set up for: its wires
                # may still be there, its state and wrist camera are not taken.
                pass

            elif event_id in ("arm_right", "arm_left"):
                # Source times follow the recorder's rule (see source_time.py),
                # evaluated for every sample as the recorder does.
                keep(
                    event_id,
                    _Sample(
                        event["value"],
                        source_time.joint_state(event_id, event["metadata"]),
                    ),
                )

            elif event_id in CAMERA_ORDER:
                sample = _Sample(event["value"], source_time.camera(event["metadata"]))
                keep(event_id, sample)
                heard[event_id] = time.monotonic_ns()
                if event_id in silent:
                    silent.discard(event_id)
                    print(f"{event_id} brings frames again", flush=True)
                if not (episode_active and chosen is not None):
                    continue
                if event_id not in sent_cameras():
                    continue
                # Decoded in the background, ready by the time it is shown.
                resize = chosen.resize_by_camera.get(event_id)
                sample.decoding = (
                    resize,
                    decode_pool.submit(
                        _decode_camera, event_id, sample.value.to_numpy(), resize
                    ),
                )
                if (
                    may_send()
                    and has_samples()
                    and all(
                        buffers[name][-1].source_timestamp > shown.get(name, -1)
                        for name in sent_cameras()
                    )
                ):
                    # Every camera sent has a frame that came after the last
                    # observation: send now rather than at the next tick.
                    send_observation()
                    sent_since_tick = True
    finally:
        decode_pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
