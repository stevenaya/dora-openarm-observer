# dora-openarm-observer

A [Dora](https://dora-rs.ai/) node that collects the last observation for OpenArm.

## Usage

Connect `arm_right` / `arm_left` to the arm's `state` output: a length-one
Arrow struct containing `qpos: list<float32>`. Additional state fields are
ignored; flat position arrays are not accepted. Camera inputs contain JPEG
bytes, decoded in parallel and emitted as flattened RGB lists.

Connect `command` and each configured `arm_<side>_status` as well as `tick`.
After `start`, output waits for all configured arms to report `started` or
`aligned` for the current attempt (when `episode_attempt_id` is supplied),
then waits for fresh arm and camera samples. `stop`, `intervene`, and `quit`
pause output and clear history. Startup samples are not reused.

## Settings

All settings come from one environment variable, `OBSERVER`, holding a JSON
object. There are no command-line flags and no per-setting environment
variables. Unset or empty means all defaults. An unknown key, a wrong type
(values are not converted: `"30"` is not a number) or an invalid value stops
the node at startup with an error that names `OBSERVER` and the key.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `history_delta_indices` | list of int | `[0]` | Image history rows as frame offsets |
| `history_hz` | number | `30.0` | Frequency that converts offsets to time |
| `state_history_delta_indices` | list of int or null | `null` | Independent joint-state history; null uses the image rows |
| `state_history_hz` | number or null | `null` | State history frequency; null uses `history_hz` |
| `decode_workers` | int | `4` | Persistent JPEG decode threads |
| `arms` | list of `"right"` / `"left"` | `["right", "left"]` | Arms to wait for |

```sh
export OBSERVER='{"history_delta_indices": [-24, -18, -12, -6, 0], "history_hz": 30.0}'
```

## Observation History

By default, `observation` contains one current row. With
`"history_delta_indices": [-32, 0]` it contains the nearest available snapshot
about 32 frames earlier, followed by the current snapshot.

Row order is fixed: **oldest to newest, the last row is the current frame**.
Each offset list must therefore be strictly increasing and end with `0`; other
lists are rejected at startup. Missing startup history uses the earliest
snapshot from the current episode, so padded rows can repeat IDs and times.
Position-only consumers use the output `position` field (right arm, then left).

### Metadata of `observation`

| Key | Type | Meaning |
| --- | --- | --- |
| `timestamp` | int (ns) | When the observer assembled this observation |
| `history_timestamps` | list of int (ns) | Snapshot time of each row, oldest to newest; the last equals `timestamp` |
| `source_timestamps` | str (JSON) | `{stream: [ns, ...]}`: source time of the sample used for each row |
| `history_hz` | float | The setting |
| `history_delta_indices` | str | The setting, comma-separated (`"-6,0"`) |
| `episode_number` | int | From the Start command / task prompt |
| `episode_attempt_id` | str | Only when the UI supplied one |
| `<camera>.encoding` / `.height` / `.width` | str / int / int | Per camera field; encoding is `rgb8` |
| `state_history_timestamps` | list of int (ns) | Only with an independent state history: snapshot time of each state row |
| `state_history_source_timestamps` | str (JSON) | Only with an independent state history: as `source_timestamps`, for the state rows |
| `state_history_delta_indices` | str | Only with an independent state history, comma-separated |
| `state_history_hz` | float | Only with an independent state history |

Snapshot times are observer clock times in Unix nanoseconds. Source times say
when each sample was produced. `source_timestamps` is a JSON string because
Dora metadata has no mapping type; it has one list per stream that contributes
to a row, one entry per row:

- `state_right`, `state_left`: the arm joint state (`arm_right` / `arm_left` inputs);
- the camera field names, e.g. `camera_wrist_right`, `camera_ceiling`.

`state_history_source_timestamps` only has the `state_*` streams.

The source time is computed by `source_time.py`, which is byte-identical in
`dora-openarm-dataset-recorder`: a camera frame uses the message `timestamp`;
a joint state uses `observation_timestamp` when the first arm sample of the
process carries it, otherwise `timestamp`, and a later sample without the
selected field is an error. Time values that Dora delivers as `datetime` are
converted to nanoseconds, rounding up. When observer and recorder are wired to
the same outputs, a source time equals the timestamp (and camera file name)
the recorder stores for that sample.

### Independent State History

An optional state history can use a different set of offsets from the image rows:

```sh
export OBSERVER='{"history_delta_indices": [-24, -18, -12, -6, 0], "state_history_delta_indices": [-6, -5, -4, -3, -2, -1, 0], "state_history_hz": 30.0}'
```

The example still emits **five image rows** with the same five `position`
rows. An optional `state_history: list<list<float32>>` field holds the independent
seven-by-DOF matrix only on the last (current) image row; its other rows are null.
No extra history images are serialized. All times use the same snapshot clock
as image history. The shared snapshot buffer covers the longer of the two
requested time windows, and both histories clear on episode lifecycle changes.
Missing startup state samples repeat the current episode's earliest snapshot.
Consumers that need dense state history must read the explicit field instead of
assuming the sparse `position` rows have changed meaning.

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
