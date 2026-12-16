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

"""Guard for tests/mrv2: an autouse fixture makes vllm.LLM.__init__() raise."""

import pytest
from vllm import LLM


@pytest.fixture(autouse=True)
def _no_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_llm_init(*args: object, **kwargs: object) -> None:
        raise RuntimeError("tests/mrv2 must not construct vllm.LLM(); use fakes instead")

    monkeypatch.setattr(LLM, "__init__", _raise_llm_init)
