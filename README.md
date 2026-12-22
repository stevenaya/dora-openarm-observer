# dora-openarm-observer

A [Dora](https://dora-rs.ai/) node that turns the OpenArm arms' states and
camera frames into observations for the policy node. It keeps each input's
recent samples, and sends an observation as soon as every camera sent has a
new frame. Each observation holds the history the model reads: rows of images
and rows of state, each row showing every input's sample nearest to the time
the row asks for.

## Usage

```yaml
- id: observer
  path: dora-openarm-observer
  env:
    # Room for several observations; without it large ones are sent slowly.
    DORA_NODE_SHM_POOL_SIZE: '268435456'
  inputs:
    tick: dora/timer/millis/33
    arm_right: arm-right/state
    arm_left: arm-left/state
    arm_right_status: arm-right/status
    arm_left_status: arm-left/status
    camera_wrist_right: camera-wrist-right/image
    camera_wrist_left: camera-wrist-left/image
    camera_head_left: camera-head-stereo-splitter/image_0
    camera_head_right: camera-head-stereo-splitter/image_1
    camera_ceiling: camera-ceiling/image
    command: evaluation-ui/arm_command
    task_prompt: evaluation-ui/task_prompt
    config: policy-server/observer_config
  outputs:
    - observation
```

## What it does

- **What to send.** The policy node says it with `config` at every Start, from
  the model card: which cameras, the times of the image and state rows, and how
  each camera's images are cut and resized. Nothing is sent before.
- **Episodes.** `start` on `command` begins one and must name it with
  `episode_attempt_id`; `stop`, `intervene` and `quit` end it. Observations
  begin once every arm has answered the Start as ready and, when `task_prompt`
  is wired, the episode's prompt has come; they show nothing from before. What
  belongs to an episode is decided by the time Dora says a message was sent,
  so a prompt or an answer that arrives before its Start still counts.
- **When.** By default an observation goes out as soon as every camera sent
  has a new frame; the `tick` sends one when the frames have not, for instance
  when a camera falls silent. With `"send_on": "tick"` one goes out on every
  tick instead, showing the newest samples at that time: the observations come
  at the tick's rate, which may be above the cameras'. A silent camera is
  reported once in the log.
- **History.** Each input's samples are kept by the time they were taken. Each
  row asks for the observation's time plus its offset and shows every input's
  sample nearest to it; the rows report the times they ask for, and when each
  sample shown was taken.
- **Images.** Every input named `camera_…` is a camera: a new one only needs to
  be wired. A frame of a camera sent is decoded to RGB, cut and resized as soon
  as it comes, once. Cameras not sent are neither waited for nor decoded.
- **Extras.** Inputs declared in the settings, each a simple value or a struct
  of them, are passed on in the observation's `extras` field: the episode's
  newest value, or null until one comes, and when it was sent.

[docs/observation.md](docs/observation.md) describes the interfaces, the
message formats, the loop, episodes, history and times, images and the edge
cases.

## Settings

The startup settings come from one environment variable, `OBSERVER`, holding a
JSON object. Unset or empty means all defaults. Text that is not a JSON object
stops the node at startup with an error that names `OBSERVER`; an unknown key, a
wrong type (values are not converted: `"4"` is not a number) or an invalid value
does too, and the error names the key.

| Key | Default | Meaning |
| --- | --- | --- |
| `decode_workers` | `4` | JPEG decode threads; an integer above 0 |
| `arms` | `["right", "left"]` | The arms observed: `"right"` and/or `"left"`, each once, in any order (output is always right first). An arm left out may be wired; its state and status are ignored. |
| `extras` | `{}` | Inputs passed on as they come: name -> `"bool"`, `"int64"`, `"float64"`, `"string"`, or an object of those for a struct. Each is wired as an input of that name. |
| `send_on` | `"frames"` | When observations are sent: `"frames"`, as soon as every camera sent has a new frame, the tick only when none has; `"tick"`, on every tick. |

```sh
export OBSERVER='{"decode_workers": 6, "extras": {"phase": "int64"}}'
```

Sending on the tick, the tick sets the observations' rate. Give the observer
a timer of its own, with a period other than the cameras' (one with the same
period is the same timer, and comes just before their frames), and a queue of
one, so that ticks do not pile up when building an observation takes longer:

```yaml
  inputs:
    tick:
      source: dora/timer/millis/10
      queue_size: 1
```

What an observation holds is not a setting: it follows from what the model
reads, and the policy node says it with the `config` input.

## Development

```console
PYTHONPATH=src python -m pytest
ruff check src tests
```

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
