# dora-openarm-observer

A [Dora](https://dora-rs.ai/) node that turns the OpenArm arms' states and
camera frames into observations for the policy node. It keeps each input's
recent samples, and sends an observation on every tick. Each observation holds
the history the model reads: rows of images and rows of state, each row showing
every input's sample nearest to the time the row asks for.

## Usage

```yaml
- id: observer
  path: dora-openarm-observer
  env:
    # Room for several observations; without it large ones are sent slowly.
    DORA_NODE_SHM_POOL_SIZE: '268435456'
  inputs:
    # The observations' rate (see "When").
    tick:
      source: dora/timer/millis/10
      queue_size: 1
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
- **When.** An observation goes out on every `tick`, showing the newest
  samples at that time, so the tick's rate is the observations' rate and may be
  above the cameras'. A camera without a new frame shows its last one again; one
  silent for a second is reported once in the log. A tick at the cameras' rate
  may settle at a phase where every observation shows the frames of the period
  before. The cameras' own Dora timer makes this likely: the cameras take a
  frame on its tick, the frame arrives after that tick, and the observer can
  send it only at the next one. A faster tick makes this less likely, but the
  image delay then varies from one observation to the next; which tick to use
  is still open. A queue of one keeps ticks from piling up when building an
  observation takes longer than the period.
- **History.** Each input's samples are kept by the time they were taken. Each
  row asks for the observation's time plus its offset and shows every input's
  sample nearest to it; the rows report the times they ask for, and when each
  sample shown was taken.
- **Images.** Every input named `camera_…` is a camera: a new one only needs to
  be wired. A frame is JPEG or raw (`bgr8`, `rgb8`), as its metadata says. A
  frame of a camera sent is made into an RGB image, cut and resized as soon as it
  comes, once; a raw frame needs no decoding and is cut before it is converted.
  Cameras not sent are neither waited for nor made into images. The setting
  `regions` gives the part of a camera's frames the model reads, such as one
  half of a stereo camera's frame; the model's resize counts from it.
- **Extras.** Inputs declared in the settings, each a simple value or a struct
  of them, are passed on in the observation's `extras` field: the episode's
  newest value, or null until one comes, and when it was sent.

[docs/observation.md](docs/observation.md) describes the interfaces, the
message formats, the loop, episodes, history and times, images and the edge
cases.

## Settings

Each startup setting is taken from the node's arguments (`--decode-workers 6`),
else its environment variables (`OBSERVER_DECODE_WORKERS=6`), else the
experiment file that `OPENARM_CONFIG` names (under `nodes:` and the node's id in
the dataflow), else the default. `dora-openarm-observer --help` lists the
arguments. `arms`, `extras` and `regions` are JSON in an argument or variable
and YAML in the experiment file. An unknown key, a wrong type or an invalid
value stops the node at startup with an error that names the key.

With an experiment file, give all of the node's settings there, and none as
arguments or environment variables in the dataflow: those come first and would
override the file without a word.

| Key | Default | Meaning |
| --- | --- | --- |
| `decode_workers` | `4` | Threads that make the images; an integer above 0 |
| `arms` | `["right", "left"]` | The arms observed: `"right"` and/or `"left"`, each once, in any order (output is always right first). An arm left out may be wired; its state and status are ignored. |
| `extras` | `{}` | Inputs passed on as they come: name -> `"bool"`, `"int64"`, `"float64"`, `"string"`, or an object of those for a struct. Each is wired as an input of that name. |
| `regions` | `{}` | The part of a camera's frames the model reads: camera input -> `[x0, y0, x1, y1]` in pixels. The model's resize counts from it; a camera without one is read whole. |

```yaml
args: --decode-workers 6 --extras '{"phase": "int64"}'
```

A stereo camera's frame wired to two cameras, `camera_head_left` and
`camera_head_right`, each reading its half, in the experiment file:

```yaml
nodes:
  observer:
    regions:
      camera_head_left: [0, 0, 1280, 720]
      camera_head_right: [1280, 0, 2560, 720]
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
