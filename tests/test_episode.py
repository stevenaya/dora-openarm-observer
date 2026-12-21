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

"""When observations are sent: the Start, its config, the arms answering it, the end."""

# ruff: noqa: D103

from concurrent.futures import ThreadPoolExecutor

from conftest import ATTEMPT, Script, qpos, selection, sent_cameras
import pyarrow as pa
import pytest

import dora_openarm_observer.main as observer


def attempt(name):
    return {"episode_attempt_id": name}


def test_observations_are_built_from_the_config_of_their_own_start(monkeypatch):
    script = Script()
    script.samples(0)  # no Start, no config: nothing
    # The config may come before its Start ...
    script.add("config", selection(), attempt("a"))
    script.start(**attempt("a"))
    script.samples(1)
    # ... or after it: what was selected for the episode before does not count.
    script.start(**attempt("b"))
    script.samples(2)
    script.add("config", selection(cameras=["camera_ceiling"]), attempt("b"))
    script.samples(3)
    # A task change gives the observations another attempt id; the selection stays.
    script.add("task_prompt", pa.array(["another task"]), attempt("c"))
    script.samples(4)

    outputs = script.run(monkeypatch)
    assert [qpos(value) for value, _ in outputs] == [
        [[1.0] * 16],
        [[3.0] * 16],
        [[4.0] * 16],
    ]
    assert [metadata["episode_attempt_id"] for _, metadata in outputs] == [
        "a",
        "b",
        "c",
    ]
    assert [sent_cameras(value) for value, _ in outputs] == [
        list(observer.CAMERA_ORDER),
        ["camera_ceiling"],
        ["camera_ceiling"],
    ]


@pytest.mark.parametrize("arms", [("right", "left"), ("right",)])
def test_a_start_waits_for_its_arms_and_for_samples_taken_after(monkeypatch, arms):
    script = Script(arms)

    def status(side, value, metadata=None):
        script.add(f"arm_{side}_status", pa.array([value]), metadata)

    for side in arms:
        status(side, "started")  # left over from before: does not answer the Start
    for number in range(2):
        identity = attempt(str(number))
        script.add("config", selection(), identity)
        script.add("command", pa.array(["start"]), identity)
        script.samples(1)
        for side in arms:
            status(side, "stopped")
            status(side, "started", attempt("old"))  # answers another Start
        script.samples(2)
        for side in arms[:-1]:
            status(side, "started", identity)
            script.samples(3)
        script.samples(4, tick=False)
        # Taken while the last arm was still starting: not the first observation.
        status(arms[-1], "started", identity)
        script.add("tick")
        script.samples(10 + number)
        for side in arms:
            status(side, "aligned")  # still ready: the history goes on
        script.add("tick")
        script.add("command", pa.array(["intervene"]))
        script.samples(20)

    outputs = script.run(monkeypatch)
    assert [qpos(value) for value, _ in outputs] == [[[10.0] * 8 * len(arms)]] * 2 + [
        [[11.0] * 8 * len(arms)]
    ] * 2
    # Each Start counts its observations from 0.
    assert [value.field("id").to_pylist() for value, _ in outputs] == [
        [0],
        [1],
        [0],
        [1],
    ]
    assert [metadata["episode_attempt_id"] for _, metadata in outputs] == [
        "0",
        "0",
        "1",
        "1",
    ]


def test_an_arm_ready_again_after_a_task_change_is_accepted(monkeypatch):
    """Its status names the Start, not the attempt the task change began."""
    script = Script()
    script.add("config", selection(), ATTEMPT)
    script.start()
    script.samples(1)
    script.add("task_prompt", pa.array(["another task"]), attempt("b"))
    script.add("arm_left_status", pa.array(["stopped"]))
    script.samples(2)
    script.add("arm_left_status", pa.array(["started"]), attempt("b"))
    script.samples(3)
    script.add("arm_left_status", pa.array(["started"]), ATTEMPT)
    script.samples(4)

    outputs = script.run(monkeypatch)
    assert [qpos(value) for value, _ in outputs] == [[[1.0] * 16], [[4.0] * 16]]


def test_a_start_without_an_attempt_id_stops_the_observer(monkeypatch):
    script = Script()
    script.add("command", pa.array(["start"]))
    with pytest.raises(RuntimeError, match="episode_attempt_id"):
        script.run(monkeypatch)


@pytest.mark.parametrize("ending", ["quit", "STOP"])
def test_quit_ends_the_loop_once_the_decoders_are_done(monkeypatch, ending):
    pools = []

    class DecodePool(ThreadPoolExecutor):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            pools.append(self)

        def shutdown(self, **kwargs):
            self.shutdown_options = kwargs
            super().shutdown(**kwargs)

    def events():
        if ending == "quit":
            yield {
                "type": "INPUT",
                "id": "command",
                "value": pa.array(["quit"]),
                "metadata": {},
            }
        else:
            yield {"type": "STOP"}
        raise AssertionError("Observer consumed another event after shutdown")

    monkeypatch.setattr(observer.dora, "Node", events)
    monkeypatch.setattr(observer, "ThreadPoolExecutor", DecodePool)
    monkeypatch.delenv("OBSERVER", raising=False)
    observer.main()
    assert len(pools) == 1 and pools[0].shutdown_options == {"wait": True}
