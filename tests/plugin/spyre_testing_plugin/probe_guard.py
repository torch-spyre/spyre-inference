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

"""Reject strict xfails outside the probe CI job, where a torch-spyre fix turns them red."""

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]):
    # Snapshot before -m deselection, so every job's collection rejects the test.
    collected = list(items)
    result = yield
    default_strict = config.getini("xfail_strict")
    offenders = [
        item.nodeid
        for item in collected
        if not item.get_closest_marker("probe")
        and not item.get_closest_marker("upstream")
        and any(m.kwargs.get("strict", default_strict) for m in item.iter_markers("xfail"))
    ]
    if offenders:
        raise pytest.UsageError(
            "strict xfail outside the probe job; move it to a tests/probes/ module with "
            "`pytestmark = pytest.mark.probe`:\n  " + "\n  ".join(offenders)
        )
    return result
