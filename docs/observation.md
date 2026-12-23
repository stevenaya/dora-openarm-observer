# How the observer works

This document describes the node in full: its interfaces and message formats,
the loop, episodes, how history rows are filled, how images are made, and the
edge cases. The settings table is in the [README](../README.md#settings).

The observer turns the arms' states and the camera frames into observations for
the policy node. It keeps every input's recent samples by the time each was
taken. What an observation holds (which cameras, which history, how images are
cut and resized) is not its own choice: the policy node tells it at every Start,
from the model card.

Code map:

| File | Holds |
| --- | --- |
| `config.py` | the startup settings and the `config` message |
| `settings.py` | where the startup settings come from: arguments, environment, the experiment file |
| `source_time.py` | when a sample was taken; byte-identical in `dora-openarm-dataset-recorder` |
| `memory.py` | keeps the memory an observation frees for the next one |
| `main.py` | Dora inputs and output, the sample buffers, the loop, building an observation |

## 1. Interfaces

| Direction | Name | Content |
| --- | --- | --- |
| input | `arm_right`, `arm_left` | The arm's state. |
| input | every input named `camera_…` (`camera_wrist_right`, `camera_ceiling`, …) | One frame: JPEG, or raw `bgr8` or `rgb8`. |
| input | `arm_right_status`, `arm_left_status` | The arm's status. |
| input | `command` | Start or Stop. |
| input | `task_prompt` | The task's text. |
| input | each declared extra | One simple value, or a struct of them, passed on as it is. |
| input | `config` | What an observation holds, from the policy node's `observer_config`. |
| input | `tick` | A Dora timer. |
| output | `observation` | One observation with its image and state history. |

Only the arms named in the setting `arms` are observed, and they are always
listed right first. An arm left out may still be wired: its state and its status
are ignored. At startup the observer reads which inputs are wired to it: every
one named `camera_…` is a camera, and one that is none of the above and no
declared extra stops it.

All times are Unix-epoch nanoseconds on this machine's wall clock
(`time.time_ns()`). The arms, the cameras, the UI and the policy node have to
use the same clock: the nodes run on one machine. Dora gives every message the
time it was sent, the metadata `timestamp`. The observer reads it on every
message and keeps the latest one seen, a time it has certainly reached: an arm's
answer counts as received then (1.3). Section 3 decides by send times which
episode a value belongs to. The metadata table of every input below lists
`timestamp`, with what else it means for that input.

### 1.1 `arm_right`, `arm_left` inputs

The value is the arm's `state`: a length-one Arrow struct of lists with at least
`qpos: list<float32>`. Every field but `bus` must be a list and not null. A flat position
array is not accepted. The `bus` field (CAN counters) is left out of
observations; every other field is passed on with its own name and type. The two
arms have to report the same fields.

| Metadata key | Type | Meaning |
| --- | --- | --- |
| `observation_timestamp` | int | When the arm node read the state: the sample's source time (4.3). |
| `timestamp` | datetime | Dora's send time. The sample's source time when the first arm sample of the process has no `observation_timestamp` (4.3); counts toward the latest send time. |

### 1.2 Camera inputs

The observer has no list of cameras: an input whose name starts with `camera_`
is one. A new camera is wired under such a name (`camera_side:
camera-side/image`) and nothing else changes; the name is the one a model card
uses for it. A camera the model does not read is simply not listed in the
card's cameras, whichever arms there are.

The setting `regions` gives, for a camera, the part of its frames the model
reads: `[x0, y0, x1, y1]` in pixels. The model's `resize` counts from that
region, so its `source` is the region's size, as for the images the model was
trained on, and the model needs to know nothing of what else the frame holds. A
stereo camera's frame holds both eyes side by side: wired to two cameras, each
reads its half. A camera without a region is read whole. A region set for an
input that is not wired stops the node at startup; one that does not fit in its
camera's frames stops it when an observation shows it.

```yaml
inputs:
  camera_head_left: camera-head-stereo/image
  camera_head_right: camera-head-stereo/image
```

```yaml
# The experiment file that OPENARM_CONFIG names
nodes:
  observer:
    regions:
      camera_head_left: [0, 0, 1280, 720]
      camera_head_right: [1280, 0, 2560, 720]

# or the node's argument
args: >-
  --regions '{"camera_head_left": [0, 0, 1280, 720],
              "camera_head_right": [1280, 0, 2560, 720]}'
```

The value is one frame as a flat uint8 array, in the encoding its metadata
gives, read for every frame: no setting says it. A `jpeg` frame is kept as it
came. A raw frame, `bgr8` or `rgb8`, is `height` x `width` x 3 bytes; it is
copied out of Dora's memory as soon as it comes, so that the camera can use
that memory again at once, however long the history the observer keeps. Any
other encoding, or a raw frame of another size, stops the node with an error
naming the camera. Only the cameras an observation shows are made into images
(section 5).

| Metadata key | Type | Meaning |
| --- | --- | --- |
| `encoding` | string | `jpeg`, `bgr8` or `rgb8`. |
| `width`, `height` | int | A raw frame's size in pixels; not read for `jpeg`. |
| `observation_timestamp` | int, optional | When the camera driver took the frame, as `dora-openarm-camera` gives it: the frame's source time (4.3). |
| `timestamp` | datetime | Dora's send time. The frame's source time when the camera's first frame has no `observation_timestamp` (4.3); counts toward the latest send time. |

### 1.3 `arm_right_status`, `arm_left_status` inputs

The first element of the value is the status as a string. `started` and
`aligned` mean the arm is ready. The arm answers a Start with a copy of that
command's metadata, the Start's `timestamp` included, so the answer appears
sent at the Start's time. An arm's change from not ready to ready therefore
counts for an episode when its `episode_attempt_id` is the Start's, a new one
for every Start, also when it arrives before the Start; the arm is ready from
when its answer was received (section 3). Other statuses are applied whatever
their metadata.

| Metadata key | Type | Meaning |
| --- | --- | --- |
| `episode_attempt_id` | string | The Start the answer belongs to. |
| `timestamp` | datetime | The Start's, passed on; only counts toward the latest send time. |

For inference the arm node runs without its align mode (`--no-align`), and its
answer to a Start is `started`. `aligned` comes only in align mode, used for the
initial alignment when collecting data: after `started` the arm is moved step by
step to the first commanded position, then reports `aligned`. The observer
sends from `started` on; it could not wait for `aligned`, because the commands
that align the arm come from chunks asked for with observations.

### 1.4 `command` input

The first element of the value is a string.

| Value | Effect |
| --- | --- |
| `start` | Begin an episode. |
| `stop`, `intervene` | End the episode; the node waits for the next Start. |
| `quit` | End the episode and the node. |
| anything else | Ignored. |

| Metadata key | Type | Meaning |
| --- | --- | --- |
| `episode_attempt_id` | string, required with `start` | Names the episode. A Start without it, or with an empty one, stops the node with an error. |
| `episode_number` | int, optional with `start` | Passed on in the observation metadata; kept from before when absent (0 until one is given). |
| `timestamp` | datetime | Dora's send time: with `start`, the start of the episode; counts toward the latest send time. |

### 1.5 `task_prompt` input

The first element of the value is the task's text.

| Metadata key | Type | Meaning |
| --- | --- | --- |
| `timestamp` | datetime | Dora's send time: decides the episode the prompt belongs to; counts toward the latest send time. |
| `episode_attempt_id` | string, optional | Replaces the id the observations carry. Another id than the Start's is a task change (section 3). |
| `episode_number` | int, optional | Replaces the number the observations carry. |

When `task_prompt` is wired, no observation of an episode is sent before a
prompt sent at or after its Start has come: each episode shows its own prompt.
The UI sends one right after every Start. A prompt sent before the Start that
arrives late is ignored. When `task_prompt` is not wired, observations carry a
null prompt.

### 1.6 Extras

Inputs declared in the setting `extras` are passed on as they come, in the
observation's `extras` field. The setting names each one and its type: one
simple value (`"bool"`, `"int64"`, `"float64"`, `"string"`), or a struct whose
fields are simple values:

```yaml
# The experiment file that OPENARM_CONFIG names
nodes:
  observer:
    extras:
      phase: int64
      grip: {mode: string, open: bool}

# or the node's argument
args: >-
  --extras '{"phase": "int64", "grip": {"mode": "string", "open": "bool"}}'
```

The input has the extra's name in the dataflow (`phase: classifier/phase`).
Every message is a length-one Arrow array of the declared type; any other
stops the node with an error naming the input. A name may not be one of the
observer's own inputs, nor start with `arm_` or `camera_`. A declared extra that
is not wired is reported at startup and stays null.

| Metadata key | Type | Meaning |
| --- | --- | --- |
| `timestamp` | datetime | Dora's send time: the value counts for the episode when sent at or after the Start, and is shown as its `source_timestamp_ns`; counts toward the latest send time. |

Observations are not held back for extras. Each one shows its newest value sent
at or after the episode's Start, or null of its type. The field holds two
structs with a field per extra: `values`, and `source_timestamp_ns`, when each
value was sent (Dora's `timestamp`) or null, like the source times of the two
tables. It always has the same type, whatever has come.

### 1.7 `config` input

A length-one Arrow struct array, sent by the policy node at every Start with
that Start's `episode_attempt_id` in the metadata. It is always the complete
selection: a later message replaces the earlier one.

| Field | Arrow type | Meaning |
| --- | --- | --- |
| `cameras` | list<string>, nullable | The cameras to send. `null`: all of them. `[]`: none. |
| `image_history_dt_ns` | list<int64> | The time of each image row, relative to the observation. |
| `state_history_dt_ns` | list<int64> | The same for the state rows. |
| `resize` | list<struct{camera, source, crop, size, interpolation}> | The cameras whose images are cut and resized before they are sent; `[]`: none. |

Each history list is strictly increasing and ends with `0`: rows run oldest to
newest, and the last row is the current sample.

A `resize` entry is `{camera: string, source: list<int64>, crop: list<int64>,
size: list<int64>, interpolation: string}` and names a camera that is sent.
Every frame of that camera must be `source` pixels (width, height); `crop` (x0,
y0, x1, y1 in source pixels, with 0 ≤ x0 < x1 ≤ width and 0 ≤ y0 < y1 ≤ height)
is cut
out and resized to `size` (width, height) with OpenCV's `INTER_AREA`
(`"area"`) or `INTER_LINEAR` (`"linear"`). The policy node takes the entries
from the model card unchanged. A camera without an entry is sent as it delivers
its frames.

The message is checked like a startup setting: an unknown or missing field, a
wrong type, a history that breaks the rule, a camera that is not wired to the
observer, a camera named twice, or a `resize` that does not fit its source or names
a camera that is not sent stops the node. A later `config` takes effect with the
next observation.

| Metadata key | Type | Meaning |
| --- | --- | --- |
| `episode_attempt_id` | string | The Start the config is for. Observations go out only while it is the last Start's. |
| `timestamp` | datetime | Dora's send time; only counts toward the latest send time. |

```js
// config: two cameras, the ceiling one cut to its centre square and resized;
// images now and 100 ms earlier, the current state only
value:    [{"cameras": ["camera_ceiling", "camera_wrist_right"],
            "image_history_dt_ns": [-100000000, 0],
            "state_history_dt_ns": [0],
            "resize": [{"camera": "camera_ceiling", "source": [960, 600], "crop": [180, 0, 780, 600],
                        "size": [224, 224], "interpolation": "area"}]}]
metadata: {"episode_attempt_id": "3f2b8c1e9a4d4f6fb7a05c2d8e1f9a37",
           "timestamp": datetime(2023, 11, 14, 22, 13, 20, 20000, tzinfo=timezone.utc)}
```

### 1.8 `tick` input

The value is not read. Every tick sends an observation (section 2), so its rate
is the observations' rate; it is also when a silent camera or a missing prompt
is noticed. Connect it to a Dora timer, with a queue of one (section 2).

| Metadata key | Type | Meaning |
| --- | --- | --- |
| `timestamp` | datetime | Dora's send time; only counts toward the latest send time. |

### 1.9 `observation` output

**Value.** A length-one Arrow struct array: what exists once per observation,
and two tables.

| Field | Arrow type | Meaning |
| --- | --- | --- |
| `id` | int64 | Counts the observations of an episode from 0. |
| `task_prompt` | string | The episode's task prompt (1.5); null when `task_prompt` is not wired. |
| `extras` | struct | Only when extras are declared: `values`, one field per extra in the declared order with the episode's value or null; `source_timestamp_ns`, one int64 per extra: when each value was sent, or null (1.6). |
| `images` | list<struct> | One row per `image_history_dt_ns` entry, oldest first. |
| `states` | list<struct> | One row per `state_history_dt_ns` entry, oldest first. |

Rows of `images`:

| Field | Arrow type | Meaning |
| --- | --- | --- |
| `timestamp_ns` | int64 | The time the row asks for: the observation's time plus the row's `image_history_dt_ns` entry. |
| `<camera>` | fixed_shape_tensor<uint8>[height, width, 3] | The RGB image of the frame nearest to that time, cut and resized when `resize` names the camera. One column per camera sent, in name order when `cameras` is null, otherwise in the order `cameras` lists them. |
| `source_timestamp_ns` | struct of int64, one per camera | When each frame shown was taken. Absent when no camera is sent. |

Rows of `states`:

| Field | Arrow type | Meaning |
| --- | --- | --- |
| `timestamp_ns` | int64 | The time the row asks for, with `state_history_dt_ns`. |
| `state` | struct of lists | Every field of the arm's state but `bus`, with the arm's own names and types (`qpos`, `qvel`, `qtorque`, …): the right arm's values followed by the left arm's, of the arms observed. |
| `source_timestamp_ns` | struct of int64, one per arm observed (`right`, `left`) | When each arm's sample shown was taken. |

The pixels of a tensor column are read without a copy. The tensor columns need pyarrow 12 or newer on both ends. Dora keeps the tensor
type because the columns are nested in the `images` struct.

**Metadata.**

| Key | Type | Meaning |
| --- | --- | --- |
| `reference_timestamp_ns` | int | The observation's time: the observer's clock when it began building it, before it waits for or runs any decode. Every row asks for it plus its offset; it equals the last row's `timestamp_ns` in both tables. The policy node counts the model's action rows from it. |
| `timestamp` | datetime | Dora's send time. |
| `episode_attempt_id` | string | From the Start; a task change replaces it. |
| `episode_number` | int | From the Start or the task prompt. |
| `state_parts` | list of strings | The arms the state lists are made of, right first: `["right", "left"]` with both arms. |
| `state_part_sizes` | list of ints | The number of joint values of each part, measured from `qpos`: `[8, 8]`. |
| `image_history_dt_ns`, `state_history_dt_ns` | list of ints | The selection in force, echoed. |
| `<camera>.encoding` | string | `rgb8`, for each camera sent. |

```js
// observation: two image rows 100 ms apart of one camera, one state row
value: [{
  "id":          42,
  "task_prompt": "pick up the cup",
  "extras":      {"values":              {"phase": 2, "grip": null},   // grip has not come yet
                  "source_timestamp_ns": {"phase": 1700000000150000000, "grip": null}},
  "images": [{"timestamp_ns": 1700000000135000000, "camera_ceiling": /* uint8 [224, 224, 3] */,
              "source_timestamp_ns": {"camera_ceiling": 1700000000121000000}},
             {"timestamp_ns": 1700000000235000000, "camera_ceiling": /* uint8 [224, 224, 3] */,
              "source_timestamp_ns": {"camera_ceiling": 1700000000221000000}}],
  "states": [{"timestamp_ns": 1700000000235000000,
              "state": {"qpos": [/* 16 values */], "qvel": [/* 16 values */], /* ... */},
              "source_timestamp_ns": {"right": 1700000000232000000, "left": 1700000000233000000}}]
}]
metadata: {"reference_timestamp_ns": 1700000000235000000,
           "episode_attempt_id": "3f2b8c1e9a4d4f6fb7a05c2d8e1f9a37", "episode_number": 3,
           "state_parts": ["right", "left"], "state_part_sizes": [8, 8],
           "image_history_dt_ns": [-100000000, 0], "state_history_dt_ns": [0],
           "camera_ceiling.encoding": "rgb8"}
```

## 2. The loop

At startup the node reads its settings, tells the allocator to keep freed memory
(section 6), and sets up a pool of up to `decode_workers` decode threads
(OpenCV's own threading is turned off: `cv2.setNumThreads(1)`). Then one thread
takes every Dora event:

- **An arm's state**: kept in that arm's buffer (section 4).
- **A camera frame**: kept in that camera's buffer. Within an episode with a
  selection, a frame of a camera sent is handed to the decode threads at once,
  made the way the selection asks (section 5).
- **An arm's status, `command`, `task_prompt`, `config`**: applied at once
  (section 3).
- **An extra**: checked against its declared type and kept for the next
  observations.
- **`tick`**: notices silent cameras and a missing prompt (section 7), and
  sends an observation.
- **Dora `STOP`**: ends the loop.

An observation may be sent only when all of these hold:

1. an episode is running;
2. the `config` held is the one for the last Start;
3. every configured arm has answered that Start with a ready status;
4. every arm observed and every camera sent have a sample of this episode, and
   so has `task_prompt` when it is wired (section 3).

Within those limits every tick sends one, showing the newest samples at that
moment; frames and arm samples send nothing. The observations therefore come at
the tick's rate, however many cameras are sent and at whatever rates they run: a
camera without a new frame shows its last one again, its age in
`source_timestamp_ns`, while the arms' rows show their newest states. With a
tick faster than the cameras, the model can be asked more often than 30 times a
second with fresh arm states.

A tick at the cameras' rate may settle at a phase where every observation
shows the frames of the period before. The cameras' own Dora timer makes this
likely: the cameras take a frame on its tick, the frame arrives after that tick,
and the observer can send it only at the next one. A faster tick makes this less
likely, but the image delay then varies from one observation to the next; which
tick to use is still open. A queue of one keeps ticks from piling up when
building an observation takes longer than the period; the observations then slow
down instead:

```yaml
inputs:
  tick:
    source: dora/timer/millis/10
    queue_size: 1
```

Building an observation: the observation's time is the observer's clock at that
moment. Each row asks for that time plus its offset, and every camera sent and
every arm shows its sample nearest to the row's time (section 4). The images of
those samples are mostly decoded already; the node waits for them, decodes any
that are not, and stacks the rows.

`quit` and Dora `STOP` end the loop. Both wait for the decode threads to finish.

## 3. Episodes

An episode begins with `start`, which names it with its `episode_attempt_id`;
every observation carries that id.

**What belongs to an episode is decided by send time.** Dora keeps the order of
one output, not between outputs: the UI's prompt, sent right after its Start,
or an arm's answer to it may arrive before the Start does. So a value counts
for the episode when it was sent at or after a starting point, wherever it
arrived; nothing is dropped for arriving early.

| Value | Counts from |
| --- | --- |
| `task_prompt`, extras | the Start's send time |
| an arm's ready answer | carrying the Start's `episode_attempt_id` (1.3); the arm is ready from when the answer was received |
| arm states and camera frames | when every configured arm is ready: the latest of those times |

A Start therefore clears the previous episode's prompt and extras without
dropping anything: they were sent before it. Arm answers to an earlier Start
carry its id. Samples taken
before every arm was ready are dropped once it is, and later arrivals of such
samples are ignored, so the first observation shows nothing of the trajectory
the arms took to get ready. The observation count starts at 0 then.

The `config` for the Start may come before or after it. One sent for another
attempt is held but sends nothing.

A change between `started` and `aligned` keeps the arm ready. A status that is
not ready stops the observations; when the arm answers ready again, with the
Start's id, the history begins again from that answer and the count restarts.

A task change is a `task_prompt` with another `episode_attempt_id`, without a
Start. The observations carry the new id from then on; the selection, the
arms' answers and the history stay. The arms still answer with the Start's id.

`stop`, `intervene` and `quit` end the episode. Nothing is sent until the next
Start.

## 4. History and times

### 4.1 Samples kept

Every input the observer samples has its own buffer, ordered by source time
(4.3). A sample that arrives late, older than the newest one, is put in its
place. Samples are kept back to the oldest row the selection held asks for, plus
100 ms, counted from the newest sample of that input; the newest sample is always
kept. Before any `config` that is 100 ms. The window is applied as samples
arrive, so a later, longer history does not bring back samples already
dropped. Frames of cameras that are not sent are kept the same way, so a camera
that is sent later shows its own past frames.

### 4.2 Rows and nearest samples

An observation's time is the observer's clock when it begins building it. Each
row asks for that time plus its offset (`image_history_dt_ns` or
`state_history_dt_ns`), and every camera sent and every arm shows its sample
whose source time is nearest to it. Of two equally near samples the earlier is
shown. A row before the first sample shows the first; the last row shows the
newest sample.

Each table has its own history, so an image row and a state row with the same
offset show samples chosen independently. The rows report the times they ask
for; what each shows is in `source_timestamp_ns`.

### 4.3 Source times

The source time of a sample is computed by `source_time.py`, which is
byte-identical in `dora-openarm-dataset-recorder`:

- a camera frame: `observation_timestamp`, when the camera driver took it, if
  the camera's first frame carries it, otherwise `timestamp`, the send time;
  each camera for itself, for the life of the process. A later frame of that
  camera without that field stops the node.
- an arm state: `observation_timestamp` when the first arm sample of the
  process carries it, otherwise `timestamp`, for both arms and for the life of
  the process. A later sample without that field stops the node.

Times that Dora delivers as `datetime` are converted to nanoseconds, rounded up.
When the observer and the recorder are wired to the same outputs, a source time
equals the timestamp (and camera file name) the recorder stores for that sample.

## 5. Images

A frame of a camera sent is made into its image as soon as it comes, in one of
the decode threads: a JPEG frame is decoded to RGB, then cut and resized as the
selection in force asks; a raw frame is cut first, so that only what is kept is
converted to RGB (from `bgr8`) and resized. The image is kept with the sample,
so each frame is made once however many rows and observations show it.

A raw frame spares the decode: in a test on the evaluation machine, a frame
reached an observation 4.6 to 4.8 ms after the camera had it, its copy out of
Dora's memory included, against 6.5 to 15 ms for JPEG frames and the stereo
camera's halves cut and encoded by a splitter.

When an observation is built, the node takes the decoded image of each frame it
shows. A frame that was not decoded yet (it came before the selection, or while
its camera was not sent), or that was made for another `resize`, is decoded now;
those decodes run in parallel in the decode threads. A camera that is newly
sent, or cut and resized otherwise, therefore shows its own past frames, made
the new way.

Cutting and resizing in the observer makes the observation smaller and spares
the model that step: the model receives images that are already its input.
Frames of cameras that are not sent are neither waited for nor decoded.

## 6. Large observations

An observation can be tens of megabytes: five full-size rows of four cameras are
about 40 MB. Give the node a Dora shared-memory pool that holds several:

```yaml
  - id: observer
    path: dora-openarm-observer
    env:
      DORA_NODE_SHM_POOL_SIZE: '268435456'
```

Without it every send falls back to a slower path that costs about 1.5 ms per
megabyte, some 60 ms for 40 MB, and the node falls behind its inputs. With it,
a 54 MB observation is sent in about 5 ms.

Every observation stacks its rows into new arrays and frees them once sent. By
default the C library hands such blocks back to the system, and the next
observation takes a page fault on every page it writes. At startup the node
therefore tells glibc to keep up to 64 MB of freed memory per heap and to serve
blocks up to 32 MB from the heap (`memory.py`). With a C library that has no
`mallopt` this is skipped and a line in the log says so; if the allocator
refuses the settings, a warning says that instead.

## 7. Edge cases

- **A camera without new frames.** A camera sent that has brought no new frame
  for a second is reported once in the log. Silence is measured from its last
  frame or from when every arm was ready, and checked on ticks while
  observations may be sent. Its last frame keeps being sent. When it brings a
  frame again, the log says so.
- **A camera without any frame**, or a wired `task_prompt` without a value,
  for this episode: nothing is sent until it comes; after a second this is
  reported once.
- **An answer, a prompt or an extra that arrives before its Start** counts once
  the Start comes, because it was sent after it (section 3).
- **An extra of another type than declared**, or with other than one value,
  stops the node.
- **An input that is neither the observer's own nor a declared extra** stops
  the node at startup.
- **A frame of another size than its `resize`**, or a JPEG of a camera sent that
  does not decode, stops the node when an observation shows it. A frame of an
  encoding other than `jpeg`, `bgr8` or `rgb8`, or a raw frame whose bytes do not
  match its `width` and `height`, stops it when it comes.
- **Frames of one camera that change size** without a `resize` stop the node
  when one observation shows frames of both sizes; with a single image row the
  column's shape simply changes from one observation to the next.
- **An arm state that is not a struct of lists with `qpos: list<float32>`**
  stops the node when an observation shows it; so do two arms whose newest
  samples report different fields.
- **An arm this observer is not set up for**: its state and status are
  ignored, even when wired. Its wrist camera, when wired, is a camera like any
  other; a model that does not read it does not list it.
- **The arms' source-time field** (4.3) is chosen by the first arm sample and
  printed once in the log: `Arm observation timestamp field: …`.
- **`quit` while waiting** for a Start, a `config` or the arms ends the node as
  well; consumers can subscribe to `observer/observation` directly, without a
  quit relay.
- **Settings are fixed for the life of the process.** What an observation holds
  changes with every `config`; the arms and the decode threads only with a
  restart of the node.
