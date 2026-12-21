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

"""Node that samples the arms and cameras on every tick and sends observations."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import cv2
import dora
import numpy as np
import pyarrow as pa
import time

from . import config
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
# Snapshots are kept this much longer than the oldest row asked for.
_WINDOW_MARGIN_NS = 100_000_000
# A camera sent that brings no new frame for this long is reported, once.
CAMERA_SILENCE_NS = 1_000_000_000


@dataclass(frozen=True)
class _Snapshot:
    """Everything sampled on one tick: the arms and the cameras being sent."""

    timestamp: int
    # State field -> its values, right arm first, then left.
    state: dict[str, pa.Array]
    # The arms the state is made of, with the number of joints of each.
    parts: dict[str, int]
    # Camera -> its image as sent. A camera taken out of the history is
    # removed here; snapshots from before a camera was added do not have it.
    cameras: dict[str, np.ndarray]
    # Source time (ns) of the sample each camera and each arm contributed.
    source_timestamps: dict[str, int]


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


def _build_snapshot(latest, timestamp, decode_pool, cameras, resize):
    """Decode the latest sample of both arms and of the cameras sent into one snapshot.

    `latest` maps each input to its sample: the Arrow `value` (an arm's
    length-one state struct, or a camera's JPEG bytes as a flat uint8 array)
    and its `source_timestamp` in ns. `cameras` are the cameras sent; `resize`
    maps a camera to how its image is cut and resized.

    JPEG decode is submitted to the persistent executor before results are
    consumed in canonical camera order.
    """
    arms, parts, source_timestamps = {}, {}, {}
    for side in ARMS:
        if f"arm_{side}" in latest:
            sample = latest[f"arm_{side}"]
            arms[side] = _arm_state(sample["value"])
            parts[side] = len(arms[side]["qpos"])
            source_timestamps[side] = sample["source_timestamp"]
    fields = list(next(iter(arms.values())))
    if any(list(state) != fields for state in arms.values()):
        raise ValueError("The arms report different state fields")
    state = {
        name: pa.concat_arrays([arms[side][name] for side in arms]) for name in fields
    }

    camera_names = tuple(cameras)
    for name in camera_names:
        source_timestamps[name] = latest[name]["source_timestamp"]
    futures = {
        name: decode_pool.submit(
            _decode_camera,
            name,
            latest[name]["value"].to_numpy(),
            resize.get(name),
        )
        for name in camera_names
    }

    cameras = {name: futures[name].result() for name in camera_names}

    return _Snapshot(
        timestamp=timestamp,
        state=state,
        parts=parts,
        cameras=cameras,
        source_timestamps=source_timestamps,
    )


def _table(rows):
    """Wrap rows as the single value of a list column."""
    return pa.ListArray.from_arrays(pa.array([0, len(rows)], type=pa.int32()), rows)


def _times(snapshots, streams):
    """Per-row source times as one struct of int64 per stream."""
    return pa.StructArray.from_arrays(
        [
            pa.array(
                [snapshot.source_timestamps[stream] for snapshot in snapshots],
                type=pa.int64(),
            )
            for stream in streams
        ],
        names=list(streams),
    )


def _camera_rows(history, rows, name):
    """Each row's snapshot for one camera: the row's own, or else the oldest that has it.

    A camera added to the history later than a row's snapshot fills that row
    with its first image.
    """
    first = next(snapshot for snapshot in history if name in snapshot.cameras)
    return [snapshot if name in snapshot.cameras else first for snapshot in rows]


def _images_table(history, rows, cameras):
    """Rows of `{timestamp_ns, <camera>..., source_timestamp_ns}`, oldest first.

    Each camera column is a fixed-shape tensor `[height, width, 3]` uint8, so a
    reader gets the shape with the data and the bytes without a copy.
    """
    arrays = [pa.array([snapshot.timestamp for snapshot in rows], type=pa.int64())]
    names = ["timestamp_ns"]
    times = []
    for name in cameras:
        sources = _camera_rows(history, rows, name)
        images = np.stack([snapshot.cameras[name] for snapshot in sources])
        arrays.append(pa.FixedShapeTensorArray.from_numpy_ndarray(images))
        names.append(name)
        times.append(_times(sources, (name,)).field(name))
    if cameras:
        arrays.append(pa.StructArray.from_arrays(times, list(cameras)))
        names.append("source_timestamp_ns")
    return _table(pa.StructArray.from_arrays(arrays, names))


def _states_table(snapshots):
    """Rows of `{timestamp_ns, state, source_timestamp_ns}`, oldest first.

    `state` has the arm's own fields, each a list with the right arm's values
    followed by the left arm's.
    """
    columns = []
    fields = list(snapshots[-1].state)
    for name in fields:
        values = [snapshot.state[name] for snapshot in snapshots]
        offsets = np.cumsum([0] + [len(value) for value in values], dtype=np.int32)
        columns.append(
            pa.ListArray.from_arrays(pa.array(offsets), pa.concat_arrays(values))
        )
    return _table(
        pa.StructArray.from_arrays(
            [
                pa.array(
                    [snapshot.timestamp for snapshot in snapshots], type=pa.int64()
                ),
                pa.StructArray.from_arrays(columns, fields),
                _times(snapshots, tuple(snapshots[-1].parts)),
            ],
            ["timestamp_ns", "state", "source_timestamp_ns"],
        )
    )


def _select(history, latest_timestamp, history_dt_ns):
    """Select the nearest snapshot for every row; startup pads with the episode's first."""
    return [
        min(history, key=lambda item: abs(item.timestamp - (latest_timestamp + dt)))
        for dt in history_dt_ns
    ]


def _build_output(history, chosen, cameras, extra):
    """Assemble one observation: its single-row value and the metadata that goes with it.

    `extra` holds the fields that exist once per observation (`id`,
    `task_prompt`, `phase_classifier_result`), each a length-one array.
    """
    latest = history[-1]
    images = _select(history, latest.timestamp, chosen.image_history_dt_ns)
    states = _select(history, latest.timestamp, chosen.state_history_dt_ns)
    value = pa.StructArray.from_arrays(
        [
            *extra.values(),
            _images_table(history, images, cameras),
            _states_table(states),
        ],
        [*extra, "images", "states"],
    )
    metadata = {
        "timestamp": latest.timestamp,
        "state_parts": list(latest.parts),
        "state_part_sizes": list(latest.parts.values()),
        "image_history_dt_ns": list(chosen.image_history_dt_ns),
        "state_history_dt_ns": list(chosen.state_history_dt_ns),
    }
    for name in cameras:
        metadata[f"{name}.encoding"] = "rgb8"
    return value, metadata


def main():
    """Sample the arms and cameras on every tick and send observations."""
    settings = config.load()
    arms = settings.arms

    node = dora.Node()
    # The latest sample of every input, and the number of the next observation.
    latest = dict.fromkeys(_inputs(arms))
    observation_id = 0
    available = tuple(name for name in CAMERA_ORDER if name in latest)
    arm_inputs = tuple(f"arm_{side}" for side in ARMS if side in arms)

    def sent(selection):
        """Name the cameras an observation of `selection` holds."""
        return available if selection.cameras is None else tuple(selection.cameras)

    source_time = SourceTime()
    policy_history = deque()
    # What to send, from the `config` input, and the attempt it was sent for.
    # Nothing is sent unless that is the attempt the last Start named.
    chosen = chosen_attempt_id = None
    started_attempt_id = None
    cv2.setNumThreads(1)
    decode_pool = ThreadPoolExecutor(
        max_workers=settings.decode_workers,
        thread_name_prefix="observer-jpeg",
    )
    episode_active = False
    episode_number = 0
    episode_attempt_id = None
    last_phase_classifier_result = None
    last_task_prompt = None
    arm_status = dict.fromkeys(f"arm_{side}_status" for side in arms)

    # When each camera last brought a frame (monotonic clock), and the cameras
    # reported as silent until they bring one again.
    heard = {}
    silent = set()

    def restart():
        """Forget what was sampled: the next observation is the first of its history."""
        nonlocal observation_id
        policy_history.clear()
        latest.update(dict.fromkeys(latest))
        observation_id = 0
        # A new sample is expected from now on.
        heard.update(dict.fromkeys(latest, time.monotonic_ns()))
        silent.clear()

    def report_silent_cameras(cameras):
        """Warn once about each camera sent that has brought no frame for a while."""
        now = time.monotonic_ns()
        for name in cameras:
            quiet_ms = (now - heard.get(name, now)) // 1_000_000
            if name in silent or quiet_ms * 1_000_000 < CAMERA_SILENCE_NS:
                continue
            silent.add(name)
            if latest[name] is None:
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

    try:
        for event in node:
            if event["type"] == "STOP":
                break
            if event["type"] != "INPUT":
                continue

            # Main process
            event_id = event["id"]
            if event_id == "tick":
                if (
                    chosen is None
                    or chosen_attempt_id != started_attempt_id
                    or not episode_active
                    or any(
                        status not in READY_STATUSES for status in arm_status.values()
                    )
                ):
                    # Nothing is sent without the selection for this episode,
                    # outside an episode, or before every arm is ready.
                    continue
                report_silent_cameras(sent(chosen))
                if any(latest[name] is None for name in (*arm_inputs, *sent(chosen))):
                    # Nor before both arms and every camera sent have a sample
                    # taken since.
                    continue

                # The observation's time: taken before decoding, so that what
                # follows counts as delay after it.
                timestamp = time.time_ns()
                policy_history.append(
                    _build_snapshot(
                        latest,
                        timestamp,
                        decode_pool,
                        sent(chosen),
                        chosen.resize_by_camera,
                    )
                )
                oldest = timestamp - chosen.window_ns - _WINDOW_MARGIN_NS
                while policy_history[0].timestamp < oldest:
                    policy_history.popleft()

                phase = last_phase_classifier_result
                if phase is not None and len(phase) != 1:
                    raise ValueError(
                        "Phase classifier result must contain exactly one row"
                    )
                output, metadata = _build_output(
                    policy_history,
                    chosen,
                    sent(chosen),
                    {
                        "id": pa.array([observation_id], type=pa.int64()),
                        "task_prompt": pa.array([last_task_prompt], type=pa.string()),
                        "phase_classifier_result": (
                            pa.nulls(1) if phase is None else phase
                        ),
                    },
                )
                metadata["episode_number"] = episode_number
                metadata["episode_attempt_id"] = episode_attempt_id
                node.send_output("observation", output, metadata)
                observation_id += 1

            elif event_id == "config":
                # Takes effect with the next tick. The snapshots already taken
                # stay; a camera no longer sent, or now cut or resized
                # otherwise, is taken out of them.
                previous = chosen
                chosen = config.selection(event["value"], available)
                if previous is not None:
                    before, after = previous.resize_by_camera, chosen.resize_by_camera
                    dropped = [
                        name
                        for name in sent(previous)
                        if name not in sent(chosen)
                        or before.get(name) != after.get(name)
                    ]
                    for snapshot in policy_history:
                        for name in dropped:
                            snapshot.cameras.pop(name, None)
                            snapshot.source_timestamps.pop(name, None)
                chosen_attempt_id = event["metadata"].get("episode_attempt_id")

            elif event_id == "command":
                command = event["value"][0].as_py()
                if command in START_COMMANDS:
                    episode_active = True
                    arm_status = dict.fromkeys(arm_status)
                    episode_number = int(
                        event["metadata"].get("episode_number", episode_number)
                    )
                    episode_attempt_id = event["metadata"].get("episode_attempt_id")
                    if (
                        not isinstance(episode_attempt_id, str)
                        or not episode_attempt_id
                    ):
                        raise RuntimeError(
                            "A start command needs episode_attempt_id in its metadata"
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
                    # Start with fresh images/state, not samples from the startup trajectory.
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
            elif event_id not in latest:
                # A sample of an arm this observer is not set up for: its wires
                # may still be there, its state and wrist camera are not taken.
                pass
            elif event_id in ("arm_right", "arm_left"):
                # Source times follow the recorder's rule (see source_time.py),
                # evaluated for every sample as the recorder does.
                latest[event_id] = {
                    "value": event["value"],
                    "source_timestamp": source_time.joint_state(
                        event_id, event["metadata"]
                    ),
                }
            elif event_id in CAMERA_ORDER:
                latest[event_id] = {
                    "value": event["value"],
                    "source_timestamp": source_time.camera(event["metadata"]),
                }
                heard[event_id] = time.monotonic_ns()
                if event_id in silent:
                    silent.discard(event_id)
                    print(f"{event_id} brings frames again", flush=True)
    finally:
        decode_pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
