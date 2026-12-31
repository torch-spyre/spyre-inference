# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""init_device installs the device shims and binds the kernels before building the runner,
load_model freezes the GC heap after the load, not before it, and compile_or_warm_up_model
unfreezes and refreezes it only after warming up.

Checked on source rather than by running either method: the real thing needs a card,
and neither branches around any of this, so source order is runtime order.
"""

import inspect

from spyre_inference.v1.worker.spyre.worker import SpyreWorkerV2


def test_init_device_installs_shims_and_binds_kernels_before_building_the_runner() -> None:
    """GPUModelRunner.__init__ constructs a real torch.cuda.Stream, so
    device_shims.install() has to run before the runner is built, and
    kernels.bind_or_raise() before anything the runner constructs needs a
    bound kernel."""
    source = inspect.getsource(SpyreWorkerV2.init_device)
    markers = [
        "device_shims.install()",
        "kernels.bind_or_raise()",
        "SpyreModelRunnerV2(",
    ]
    positions = [source.index(marker) for marker in markers]
    assert positions == sorted(positions), (
        f"expected {markers} in that order in SpyreWorkerV2.init_device"
    )


def test_warmup_freezes_the_gc_heap_after_warming_up() -> None:
    source = inspect.getsource(SpyreWorkerV2.compile_or_warm_up_model)
    markers = ["warming_up_model()", "gc.unfreeze()", "freeze_gc_heap()"]
    positions = [source.index(marker) for marker in markers]
    assert positions == sorted(positions)


def test_load_model_freezes_the_gc_heap_after_loading() -> None:
    source = inspect.getsource(SpyreWorkerV2.load_model)
    assert source.index("super().load_model(") < source.index("freeze_gc_heap()")


def test_init_device_does_not_freeze_the_gc_heap() -> None:
    """A freeze before the load leaves gemma-4-31B's weights no room on the card."""
    assert "freeze_gc_heap" not in inspect.getsource(SpyreWorkerV2.init_device)
