# dora-openarm-observer

A [Dora](https://dora-rs.ai/) node that turns the OpenArm arms' states and
camera frames into observations for the policy node. It keeps each input's
recent samples, and sends an observation as soon as every camera sent has a
new frame. Each observation holds the history the model reads: rows of images
and rows of state, each row showing every input's sample nearest to the time
the row asks for.

## Inputs and output

| Input | Value | |
| --- | --- | --- |
| `arm_right`, `arm_left` | The arm's `state`: a length-one Arrow struct of lists with at least `qpos: list<float32>` | Flat position arrays are not accepted |
| `camera_wrist_right`, `camera_wrist_left`, `camera_head_left`, `camera_head_right`, `camera_ceiling` | JPEG bytes as a flat uint8 array | |
| `arm_right_status`, `arm_left_status` | The arm's status (`started`, `aligned`, ...) | |
| `command` | `start`, `stop`, `intervene`, `quit` | |
| `task_prompt` | The task's text | |
| `phase_classifier_result` | One row, passed on as it is | Optional |
| `config` | What an observation holds | From the policy node's `observer_config` output |
| `tick` | Anything | A Dora timer; see below |

The output is `observation`.

Only the configured arms (setting `arms`) are taken: an arm left out may still
be wired, but its state and wrist camera are ignored.

An observation can be tens of megabytes: five full-size rows of four cameras
are 40 MB. Give the node a Dora shared-memory pool that holds several, or
every send falls back to a slower path and the node falls behind its inputs:

```yaml
  - id: observer
    path: dora-openarm-observer
    env:
      DORA_NODE_SHM_POOL_SIZE: '268435456'
```

## Settings

The startup settings come from one environment variable, `OBSERVER`, holding a
JSON object. Unset or empty means all defaults. An unknown key, a wrong type
(values are not converted: `"4"` is not a number) or an invalid value stops
the node at startup with an error that names `OBSERVER` and the key.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `decode_workers` | int | `4` | JPEG decode threads |
| `arms` | list of `"right"` / `"left"` | `["right", "left"]` | The arms observed |

```sh
export OBSERVER='{"decode_workers": 6}'
```

What an observation holds is not a setting: it follows from what the model
reads, and the policy node says it with the `config` input.

## The `config` input

A length-one Arrow struct array. The policy node sends it at every Start, with
that Start's `episode_attempt_id` in the metadata. It is always the complete
selection: a later message replaces the earlier one.

| Field | Arrow type | Meaning |
| --- | --- | --- |
| `cameras` | list<string>, nullable | The cameras to send. `null`: all of them. `[]`: none. |
| `image_history_dt_ns` | list<int64> | The time of each image row, in nanoseconds relative to the observation |
| `state_history_dt_ns` | list<int64> | The same for the state rows |
| `resize` | list<struct> | The cameras whose images are cut and resized before they are sent; `[]`: none |

Each history list is strictly increasing and ends with `0`: rows run **oldest
to newest, the last row is the current sample**.

Each `resize` entry is `{camera: string, source: list<int64>, crop:
list<int64>, size: list<int64>, interpolation: string}`. Every frame of that
camera must be `source` pixels (width, height); a frame of another size stops
the node. `crop` (x0, y0, x1, y1 in source pixels) is cut out and resized to
`size` (width, height) with OpenCV's `INTER_AREA` (`"area"`) or `INTER_LINEAR`
(`"linear"`). The camera must be one that is sent. The policy node takes these
entries from the model card unchanged. A camera without an entry is sent as it
delivers its images.

The message is checked like a startup setting: an unknown field, a wrong type,
a history that breaks the rule, a camera this observer does not have or a
`resize` that does not fit stops the node.

A later `config` takes effect with the next observation. Every input's samples
are kept as they came, so a camera newly sent, or cut and resized otherwise,
shows its own past frames, made the new way.

## When observations are sent

- **Only within an episode.** `start` begins one; it must carry
  `episode_attempt_id` in its metadata, or the node stops. `stop`, `intervene`
  and `quit` end it.
- **Only with the `config` of that Start**: the one whose `episode_attempt_id`
  equals the command's. Which of the two arrives first does not matter. A task
  change (`task_prompt` with another `episode_attempt_id`, without a Start)
  gives the observations the new id and keeps the selection.
- **Only once every configured arm has answered the Start**: reported `started`
  or `aligned` with the Start's `episode_attempt_id`. When they all have, the
  samples taken so far are dropped, so the first observation shows none from
  the startup trajectory.
- **Only once both arms and every camera sent have a sample** taken since then.
  Cameras not sent are neither waited for nor decoded.

Within those limits, an observation is sent as soon as every camera sent has a
frame that came after the last observation. The `tick` sends one when no new
frames have since the tick before: when a camera brings none, or when no camera
is sent. Connect it to a Dora timer at the cameras' rate.

A camera sent that has brought no new frame for a second while observations are
due is reported once in the log: its last frame keeps being sent, or, when it
has brought none since the samples were dropped, nothing is sent until it
does. Its next frame is reported too.

Start, Stop and the arms all becoming ready drop the samples and restart the
observation count.

## History and times

The observer keeps each input's recent samples by source time, back to the
oldest row asked for plus 100 ms. An observation's time is the observer's clock
when it began building it. Each row asks for that time plus its offset, and
every camera sent and every arm shows its sample whose source time is nearest
to it; rows from before the samples began show the first one.

A frame of a camera sent is decoded, cut and resized in the decode threads as
soon as it comes, and kept for every row that shows it, so each frame is
decoded once. The observer keeps the memory an observation frees, up to 64 MB a heap,
for the next one.

The observer's clock and the source times must be the same clock: the nodes run
on one machine.

The source time of a sample is computed by `source_time.py`, which is
byte-identical in `dora-openarm-dataset-recorder`: a camera frame uses the
message `timestamp`; a joint state uses `observation_timestamp` when the first
arm sample of the process carries it, otherwise `timestamp`, and a later sample
without the selected field is an error. Time values that Dora delivers as
`datetime` are converted to nanoseconds, rounding up. When observer and
recorder are wired to the same outputs, a source time equals the timestamp
(and camera file name) the recorder stores for that sample.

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

The tensor columns need pyarrow 12 or newer on both ends. Dora keeps the tensor
type because the columns are nested in the `images` struct.

**Metadata.**

| Key | Type | Meaning |
| --- | --- | --- |
| `timestamp` | int (ns) | The observation's time: the observer's clock when it began building it, before decoding. Equals the last row's `timestamp_ns` in both tables. |
| `episode_number` | int | From the Start command or the task prompt |
| `episode_attempt_id` | str | From the Start command; a task change without a Start replaces it |
| `<camera>.encoding` | str | `rgb8`, for each camera sent |
| `state_parts` | list of str | The arms the state lists are made of, in order: `["right", "left"]` |
| `state_part_sizes` | list of int | The number of joint values of each part, measured from `qpos`: `[8, 8]` |
| `image_history_dt_ns` | list of int | The selection in force, echoed |
| `state_history_dt_ns` | list of int | The selection in force, echoed |

Times are Unix nanoseconds.

## Ending

`quit` ends the observer and closes its observation output, also while waiting
for a Start or for the arms. Dora `STOP` ends the loop too. Both wait for the
decode threads to finish. `stop` and `intervene` end the episode but keep the
node available for another Start. The tick input can therefore connect
directly to a Dora timer, and consumers can subscribe directly to
`observer/observation` without a quit relay.

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
