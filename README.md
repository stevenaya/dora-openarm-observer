# dora-openarm-observer

A [Dora](https://dora-rs.ai/) node that collects the last observation for OpenArm.

## Usage

Connect `arm_right` / `arm_left` to the arm's `state` output: a length-one
Arrow struct of lists with at least `qpos: list<float32>`. Flat position arrays
are not accepted. Camera inputs contain JPEG bytes, decoded in parallel.

Connect `command` and each configured `arm_<side>_status` as well as `tick`,
and `config` to the policy node's `observer_config` output.
After `start`, output waits for all configured arms to report `started` or
`aligned` for the current attempt, then waits for fresh samples of both arms
and of the cameras sent. `stop`, `intervene`, and `quit` pause output and clear history.
Startup samples are not reused. A `start` without `episode_attempt_id` in its
metadata stops the node.

An observation is sent as soon as every camera sent has a frame that came after
the last observation, so it shows the newest frames without waiting for a tick.
The tick sends one when no new frames have since the tick before: when a
camera brings none, or when no camera is sent.

## Settings

The startup settings come from one environment variable, `OBSERVER`, holding a
JSON object. There are no command-line flags and no per-setting environment
variables. Unset or empty means all defaults. An unknown key, a wrong type
(values are not converted: `"4"` is not a number) or an invalid value stops
the node at startup with an error that names `OBSERVER` and the key.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `decode_workers` | int | `4` | Persistent JPEG decode threads |
| `arms` | list of `"right"` / `"left"` | `["right", "left"]` | The arms observed: output waits for these, and only their state and wrist cameras are taken |

```sh
export OBSERVER='{"decode_workers": 6}'
```

What an observation holds is not a startup setting. It follows from what the
model reads, so the policy node says it, with the `config` input.

## The `config` input

A length-one Arrow struct array; the policy node sends it at every Start, with
that Start's `episode_attempt_id` in the metadata. It is always the complete
selection: a later message replaces the earlier one.

| Field | Arrow type | Meaning |
| --- | --- | --- |
| `cameras` | list<string>, nullable | The cameras to send. `null`: all of them. `[]`: none. |
| `image_history_dt_ns` | list<int64> | When each image row is taken, in nanoseconds relative to the observation |
| `state_history_dt_ns` | list<int64> | The same for the state rows |
| `resize` | list<struct> | The cameras whose images are cut and resized before they are sent; `[]`: none |

Each `resize` entry is `{camera: string, source: list<int64>, crop:
list<int64>, size: list<int64>, interpolation: string}`. Every frame of that
camera must be `source` pixels (width, height); a frame of another size stops
the node. `crop` (x0, y0, x1, y1 in source pixels) is cut out and resized to
`size` (width, height) with OpenCV's `INTER_AREA` (`"area"`) or `INTER_LINEAR`
(`"linear"`), in the decode threads, once per frame. The camera must be one that
is sent. The policy node takes these entries from the model card unchanged.

Each history list is strictly increasing and ends with `0`: rows run **oldest
to newest, the last row is the current sample**. The message is checked like a
startup setting: an unknown field, a wrong type, a history that breaks the rule
or a camera this observer does not have stops the node.

- Observations are sent only while the `config` held is the one for the last
  Start: its `episode_attempt_id` equals that command's. Which of the two
  arrives first does not matter, and no observation of an episode is built
  from the selection of the one before. A task change without a Start keeps
  the selection.
- Only the cameras sent are waited for and decoded; a camera not sent may
  deliver nothing at all. A camera sent that has brought
  no new frame for a second, while observations are due, is reported once in
  the log: its last frame keeps being sent, or, when it has brought none
  since the history was cleared, nothing is sent until it does. Its next frame
  is reported too. A camera without a `resize`
  entry is sent as it delivers its images.
- A later `config` takes effect with the next tick. Every input's samples
  are kept as they came, so a camera newly sent, or cut and resized otherwise,
  shows its own past frames, made the new way.

## The `observation` output

**Value.** One row with what exists once per observation and two tables:

| Field | Arrow type | Meaning |
| --- | --- | --- |
| `id` | int64 | Counts the observations of an episode from 0 |
| `task_prompt` | string | The latest `task_prompt` input; null before the first |
| `phase_classifier_result` | as received | The latest `phase_classifier_result` input; null before the first |
| `images` | list<struct> | One row per `image_history_dt_ns` entry |
| `states` | list<struct> | One row per `state_history_dt_ns` entry |

Rows of `images`:

| Field | Arrow type | Meaning |
| --- | --- | --- |
| `timestamp_ns` | int64 | The time the row asks for: the observation's `timestamp` plus the row's `image_history_dt_ns` entry |
| `<camera>` | fixed_shape_tensor<uint8>[height, width, 3] | The RGB image, cut and resized when `resize` names the camera; one column per camera sent. The shape is part of the type and the pixels are read without a copy. |
| `source_timestamp_ns` | struct of int64, one per camera | Source time of the frame each camera shows; absent when no camera is sent |

Rows of `states`:

| Field | Arrow type | Meaning |
| --- | --- | --- |
| `timestamp_ns` | int64 | The time the row asks for, with `state_history_dt_ns` |
| `state` | struct of lists | Every field of the arm's state but `bus`, with the arm's own names and types (`qpos`, `qvel`, `qtorque`, `tmos`, `trotor`, `motor_status`): the right arm's values followed by the left arm's |
| `source_timestamp_ns` | struct of int64, one per arm (`right`, `left`) | Source time of each arm's sample |

The observer keeps each input's recent samples by source time, back to the
oldest row asked for (plus 100 ms). For each row, every camera sent and every
arm shows its sample whose source time is nearest to the row's time; rows from
before the history began show the input's first sample. A frame of a camera
sent is decoded, cut and resized in the decode threads as soon as it comes,
so an observation mostly finds its frames ready; it is kept for every row that shows
it, so each frame is decoded once. The observer's clock and the source
times must be the same clock: the nodes run on one machine.

The tensor columns need pyarrow 12 or newer on both ends. Dora keeps the tensor
type because the columns are nested in the `images` struct.

**Metadata.**

| Key | Type | Meaning |
| --- | --- | --- |
| `timestamp` | int (ns) | The observation's time: the observer clock when it began building it (on the last new frame, or on the tick), before decoding. Equals the last row's `timestamp_ns` in both tables. |
| `episode_number` | int | From the Start command / task prompt |
| `episode_attempt_id` | str | From the Start command; a task change without a Start replaces it |
| `<camera>.encoding` | str | `rgb8`, for each camera sent |
| `state_parts` | list of str | The arms the state lists are made of, in order: `["right", "left"]` |
| `state_part_sizes` | list of int | The number of joint values of each part, measured from `qpos`: `[8, 8]` |
| `image_history_dt_ns` | list of int | The selection in force, echoed |
| `state_history_dt_ns` | list of int | The selection in force, echoed |

Row times and the observation's time are observer clock times in Unix
nanoseconds. Source times say when each sample was produced.

The source time is computed by `source_time.py`, which is byte-identical in
`dora-openarm-dataset-recorder`: a camera frame uses the message `timestamp`;
a joint state uses `observation_timestamp` when the first arm sample of the
process carries it, otherwise `timestamp`, and a later sample without the
selected field is an error. Time values that Dora delivers as `datetime` are
converted to nanoseconds, rounding up. When observer and recorder are wired to
the same outputs, a source time equals the timestamp (and camera file name)
the recorder stores for that sample.

## Ending

The `command` input accepts `quit` to end the observer and close its observation
output, including while waiting for Start or arm readiness. Dora `STOP` also ends
the loop. Both paths wait for the JPEG worker pool to finish. `stop` and
`intervene` clear the episode but keep the node available for another Start.
The tick input can therefore connect directly to a Dora timer, and consumers
can subscribe directly to `observer/observation` without a quit relay.

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
