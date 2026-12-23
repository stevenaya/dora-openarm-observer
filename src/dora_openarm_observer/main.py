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

An observation goes out on every tick; each of its rows shows every input's
sample nearest to the time the row asks for.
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
from .settings import SettingsUnusable, load
from .source_time import SourceTime, to_ns


START_COMMANDS = {"start"}
STOP_COMMANDS = {"stop", "intervene", "quit"}
READY_STATUSES = {"started", "aligned"}
# A wired input whose name starts so is a camera.
CAMERA_PREFIX = "camera_"
ARMS = ("right", "left")
INTERPOLATION = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR}
# Samples are kept this much longer than the oldest row asked for.
_WINDOW_MARGIN_NS = 100_000_000
# A camera sent that brings no new frame, or a wired prompt that is missing,
# for this long is reported, once.
SILENCE_NS = 1_000_000_000


@dataclass
class _Sample:
    """One message of an input, as it came, and what has been made of it."""

    # An arm's state as it came; a camera's frame (see _camera_frame).
    value: pa.Array | np.ndarray
    # When it was taken, in ns (see source_time.py).
    source_timestamp: int
    # A camera frame's encoding: jpeg, bgr8 or rgb8, and the region of it the
    # model reads (None: all of it).
    encoding: str | None = None
    region: list | None = None
    # A camera's image as sent, once decoded, and the resize it was made with.
    image: np.ndarray | None = None
    made_with: object = None
    # A decode started when the frame came: the resize and its future.
    decoding: tuple | None = None
    # An arm's state fields, once read.
    state: dict | None = None


def _cameras(wired):
    """Name the cameras: the wired inputs named camera_..., in name order."""
    return tuple(sorted(name for name in wired if name.startswith(CAMERA_PREFIX)))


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


def _camera_frame(name, value, metadata):
    """Return one camera message as it is kept, and its encoding.

    The metadata says how the frame is sent: `jpeg` bytes are kept as they
    came; a raw `bgr8` or `rgb8` frame of `height` x `width` pixels is copied
    out of Dora's memory, which the camera can then use again at once.
    """
    encoding = metadata.get("encoding")
    if encoding == "jpeg":
        return value.to_numpy(), encoding
    if encoding in ("bgr8", "rgb8"):
        width, height = metadata.get("width"), metadata.get("height")
        pixels = value.to_numpy()
        if not (isinstance(width, int) and isinstance(height, int)) or (
            pixels.size != width * height * 3
        ):
            raise ValueError(
                f"{name} sent a {encoding} frame of {pixels.size} bytes as "
                f"{width}x{height} pixels"
            )
        return pixels.reshape(height, width, 3).copy(), encoding
    raise ValueError(
        f"{name} sends frames encoded as {encoding!r}; the observer reads jpeg, "
        "bgr8 and rgb8"
    )


def _make_image(name, sample, resize):
    """Make a camera sample's RGB image `[height, width, 3]` uint8: its region, cut and resized if asked.

    A JPEG frame is decoded; a raw one is cut first, so that only what is kept
    is converted and resized.
    """
    frame, encoding, region = sample.value, sample.encoding, sample.region
    if encoding == "jpeg":
        frame = cv2.imdecode(frame, cv2.IMREAD_COLOR_RGB)
        if frame is None:
            raise ValueError(f"Failed to decode JPEG camera observation {name}")
        encoding = "rgb8"
    if region is not None:
        height, width = frame.shape[:2]
        x0, y0, x1, y1 = region
        if x1 > width or y1 > height:
            raise ValueError(
                f"{name}'s region {region} lies outside its {width}x{height} frames"
            )
        frame = frame[y0:y1, x0:x1]
    if resize is not None:
        height, width = frame.shape[:2]
        if [width, height] != resize.source:
            raise ValueError(
                f"{name} is {width}x{height}; the model's resize is for "
                f"{resize.source[0]}x{resize.source[1]} frames"
            )
        x0, y0, x1, y1 = resize.crop
        frame = frame[y0:y1, x0:x1]
    if encoding == "bgr8":
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if resize is None:
        return frame
    return cv2.resize(
        frame, tuple(resize.size), interpolation=INTERPOLATION[resize.interpolation]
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

    An image started when the frame came is waited for; one not made yet, or
    made for another resize, is made now, all in parallel.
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
            decode_pool.submit(_make_image, name, sample, resize.get(name)),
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


def _extras_field(types, current):
    """Make the `extras` field: each extra's value and when it was sent, null without one.

    `current` maps every declared extra to its (value, send time) of this
    episode, or to None.
    """
    values = pa.StructArray.from_arrays(
        [
            pa.nulls(1, type=types[name]) if item is None else item[0]
            for name, item in current.items()
        ],
        list(current),
    )
    sent = pa.StructArray.from_arrays(
        [
            pa.array([None if item is None else item[1]], type=pa.int64())
            for item in current.values()
        ],
        list(current),
    )
    return pa.StructArray.from_arrays([values, sent], ["values", "source_timestamp_ns"])


def _build_output(buffers, timestamp, chosen, cameras, arms, decode_pool, extra):
    """Assemble one observation at ``timestamp``: its single-row value and its metadata.

    `extra` holds the fields that exist once per observation (`id`,
    `task_prompt`, `extras`), each a length-one array.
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
        "reference_timestamp_ns": timestamp,
        "state_parts": list(parts),
        "state_part_sizes": list(parts.values()),
        "image_history_dt_ns": list(chosen.image_history_dt_ns),
        "state_history_dt_ns": list(chosen.state_history_dt_ns),
    }
    for name in cameras:
        metadata[f"{name}.encoding"] = "rgb8"
    return value, metadata


def _sent_ns(event):
    """When an event's message was sent: the time Dora gives it, in ns."""
    return to_ns(event["metadata"]["timestamp"])


def _check_wiring(wired, settings):
    """Refuse inputs the observer would not know; report extras nobody sends."""
    known = {
        *config.OWN_INPUTS,
        *(f"arm_{side}" for side in ARMS),
        *(f"arm_{side}_status" for side in ARMS),
        *_cameras(wired),
        *settings.extras,
    }
    unknown = sorted(wired - known)
    if unknown:
        raise config.ConfigError(
            f"Inputs {unknown} are wired to the observer but are neither its own "
            "inputs nor extras declared in OBSERVER"
        )
    unwired = sorted(set(settings.regions) - wired)
    if unwired:
        raise config.ConfigError(
            f"Regions are set for {unwired}, which are not wired to the observer"
        )
    for name in sorted(set(settings.extras) - wired):
        print(
            f"WARNING: extra {name} is declared but not wired; it stays null",
            flush=True,
        )


def main(args=None):
    """Keep the arms' and cameras' recent samples and send observations.

    ``args``: the command line, sys.argv by default.
    """
    try:
        settings = load(config.ObserverConfig, args)
    except SettingsUnusable as error:
        raise SystemExit(str(error)) from None
    keep_freed_memory()
    configured = tuple(side for side in ARMS if side in settings.arms)
    node = dora.Node()
    wired = set(node.node_config()["inputs"])
    _check_wiring(wired, settings)
    extra_types = settings.extra_types
    source_time = SourceTime()
    cv2.setNumThreads(1)
    decode_pool = ThreadPoolExecutor(
        max_workers=settings.decode_workers,
        thread_name_prefix="observer-images",
    )

    # The recent samples of every input, oldest first: the configured arms'
    # states and every camera wired.
    available = _cameras(wired)
    arm_inputs = tuple(f"arm_{side}" for side in configured)
    buffers = {name: deque() for name in (*arm_inputs, *available)}

    # What to send, from the `config` input, and the attempt it was sent for.
    # Nothing is sent unless that is the attempt the last Start named.
    chosen = chosen_attempt_id = None
    # The episode: its Start and when it was sent, and since when its samples
    # count (once every arm was ready). A prompt or an extra counts for the
    # episode when it was sent at or after the Start, wherever it arrived.
    started_attempt_id = None
    episode_active = False
    start_ns = ready_ns = None
    episode_number = 0
    episode_attempt_id = None
    # The latest send time of any message so far: a time the observer has
    # certainly reached, on the clock samples are stamped with.
    latest_sent_ns = 0
    # Each arm's last status (value, attempt id, when it was received), and
    # since when it is ready for this Start.
    statuses = dict.fromkeys(f"arm_{side}_status" for side in configured)
    ready_since = dict.fromkeys(statuses)
    # The newest task prompt and extras, each with when it was sent.
    prompt = None
    extras = {}

    # The number of the next observation.
    observation_id = 0

    # When each camera last brought a frame, or the prompt was first waited
    # for (monotonic clock), and what was reported as missing until it comes.
    heard = {}
    silent = set()

    def sent_cameras():
        """Name the cameras the observations of the selection held show."""
        return available if chosen.cameras is None else tuple(chosen.cameras)

    def counts(sent_ns):
        """Whether a value sent at ``sent_ns`` belongs to this episode."""
        return start_ns is not None and sent_ns >= start_ns

    def readiness(name, value, attempt_id, received_ns):
        """Since when an arm is ready for this Start after this status, or None."""
        if not episode_active or value not in READY_STATUSES:
            return None
        if ready_since[name] is not None:
            # started -> aligned: still ready since the answer to the Start.
            return ready_since[name]
        # The arm answers a Start with that command's metadata, the Start's
        # send time included: the id, new for every Start, tells which one.
        # It is ready from when its answer was received at the latest.
        if attempt_id == started_attempt_id:
            return received_ns
        return None

    def begin_history():
        """Every arm is ready: the samples count from the last one's answer on."""
        nonlocal ready_ns, observation_id
        ready_ns = max(ready_since.values())
        for samples in buffers.values():
            while samples and samples[0].source_timestamp <= ready_ns:
                samples.popleft()
        observation_id = 0
        # A new sample is expected from now on; the prompt is waited for
        # since the Start.
        heard.update(dict.fromkeys(buffers, time.monotonic_ns()))
        silent.intersection_update({"task_prompt"})

    def update_readiness(*names):
        """Read the arms' last statuses again (all, or those named).

        The history begins once every arm is ready.
        """
        nonlocal ready_ns
        was_ready = ready_ns is not None
        for name in names or statuses:
            last = statuses[name]
            ready_since[name] = None if last is None else readiness(name, *last)
        if any(since is None for since in ready_since.values()):
            ready_ns = None
        elif not was_ready:
            begin_history()

    def keep(name, sample):
        """Keep one input's sample, as far back as the selection's history asks.

        Return whether it was kept: one taken before the history began is not.
        """
        if ready_ns is not None and sample.source_timestamp <= ready_ns:
            return False
        window = 0 if chosen is None else chosen.window_ns
        _keep(buffers[name], sample, window + _WINDOW_MARGIN_NS)
        return True

    def episode_prompt():
        """Return this episode's task prompt, or None."""
        return prompt[0] if prompt is not None and counts(prompt[1]) else None

    def prompt_missing():
        """Whether the prompt is wired and this episode has none yet."""
        return "task_prompt" in wired and episode_prompt() is None

    def may_send():
        """Whether this episode's selection is held and every arm has answered its Start."""
        return (
            chosen is not None
            and chosen_attempt_id == started_attempt_id
            and episode_active
            and ready_ns is not None
        )

    def has_values():
        """Whether every arm, camera sent and wired prompt has this episode's value."""
        if prompt_missing():
            return False
        return all(buffers[name] for name in (*arm_inputs, *sent_cameras()))

    def report_missing():
        """Warn once about each camera sent, or the prompt, missing for a while."""
        now = time.monotonic_ns()
        waited = [(name, bool(buffers[name])) for name in sent_cameras()]
        if prompt_missing():
            waited.append(("task_prompt", False))
        for name, has_value in waited:
            quiet_ms = (now - heard.get(name, now)) // 1_000_000
            if name in silent or quiet_ms * 1_000_000 < SILENCE_NS:
                continue
            silent.add(name)
            if not has_value:
                print(
                    f"WARNING: {name} has brought no value for this episode in "
                    f"{quiet_ms} ms; no observation is sent until it does",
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
        fields = {
            "id": pa.array([observation_id], type=pa.int64()),
            "task_prompt": pa.array([episode_prompt()], type=pa.string()),
        }
        if extra_types:
            fields["extras"] = _extras_field(
                extra_types,
                {
                    name: extras[name]
                    if name in extras and counts(extras[name][1])
                    else None
                    for name in extra_types
                },
            )
        output, metadata = _build_output(
            buffers,
            timestamp,
            chosen,
            sent_cameras(),
            configured,
            decode_pool,
            fields,
        )
        metadata["episode_number"] = episode_number
        metadata["episode_attempt_id"] = episode_attempt_id
        node.send_output("observation", output, metadata)
        observation_id += 1

    try:
        for event in node:
            if event["type"] == "STOP":
                break
            if event["type"] != "INPUT":
                continue
            event_id = event["id"]
            latest_sent_ns = max(latest_sent_ns, _sent_ns(event))

            if event_id == "tick":
                # Nothing is sent without the selection for this episode,
                # outside an episode, or before every arm is ready.
                if not may_send():
                    continue
                report_missing()
                if has_values():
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
                    start_ns = _sent_ns(event)
                    episode_number = int(
                        event["metadata"].get("episode_number", episode_number)
                    )
                    # A task change gives the observations another attempt id
                    # without a Start; the selection stays that of this Start.
                    started_attempt_id = episode_attempt_id
                    ready_ns = None
                    ready_since = dict.fromkeys(statuses)
                    # The prompt is waited for from now on.
                    heard["task_prompt"] = time.monotonic_ns()
                    silent.discard("task_prompt")
                    # An answer to this Start that came before it counts too.
                    update_readiness()
                elif command in STOP_COMMANDS:
                    episode_active = False
                    start_ns = ready_ns = None
                    ready_since = dict.fromkeys(statuses)
                    if command == "quit":
                        break

            elif event_id in statuses:
                # Its own timestamp may be the Start's, passed on: it counts
                # as received after every message seen so far.
                statuses[event_id] = (
                    event["value"][0].as_py(),
                    event["metadata"].get("episode_attempt_id"),
                    latest_sent_ns,
                )
                update_readiness(event_id)

            elif event_id == "task_prompt":
                sent_ns = _sent_ns(event)
                if episode_active and not counts(sent_ns):
                    # Sent for an earlier episode, and late.
                    continue
                prompt = (event["value"][0].as_py(), sent_ns)
                if episode_active:
                    episode_number = int(
                        event["metadata"].get("episode_number", episode_number)
                    )
                    episode_attempt_id = event["metadata"].get(
                        "episode_attempt_id", episode_attempt_id
                    )

            elif event_id in extra_types:
                value = event["value"]
                if len(value) != 1 or value.type != extra_types[event_id]:
                    raise ValueError(
                        f"{event_id} must be one {extra_types[event_id]} value, "
                        f"got {len(value)} of {value.type}"
                    )
                sent_ns = _sent_ns(event)
                if event_id not in extras or sent_ns >= extras[event_id][1]:
                    extras[event_id] = (value, sent_ns)

            elif event_id not in buffers:
                # The state or status of an arm this observer is not set up
                # for: its wires may still be there, they are not read.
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

            elif event_id in available:
                frame, encoding = _camera_frame(
                    event_id, event["value"], event["metadata"]
                )
                sample = _Sample(
                    frame,
                    source_time.camera(event_id, event["metadata"]),
                    encoding=encoding,
                    region=settings.regions.get(event_id),
                )
                if not keep(event_id, sample):
                    continue
                heard[event_id] = time.monotonic_ns()
                if event_id in silent:
                    silent.discard(event_id)
                    print(f"{event_id} brings frames again", flush=True)
                if not episode_active or chosen is None:
                    continue
                if event_id not in sent_cameras():
                    continue
                # Made in the background, ready by the time it is shown.
                resize = chosen.resize_by_camera.get(event_id)
                sample.decoding = (
                    resize,
                    decode_pool.submit(_make_image, event_id, sample, resize),
                )
    finally:
        decode_pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
