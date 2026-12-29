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

"""``device_greedy.PLAIN_COMPUTE_LOGITS`` has to track the model code.

The device path calls the logits processor directly instead of ``compute_logits``, so
it is only exact for a class whose ``compute_logits`` is that call and nothing else. A
vLLM bump that changes one of the listed classes fails here, not in the sampled tokens.
"""

import ast
import importlib
import inspect
import textwrap

import pytest
from vllm.model_executor.models.registry import _VLLM_MODELS

from spyre_inference.models import spyre_models
from spyre_inference.v1.sample.device_greedy import DELEGATING_COMPUTE_LOGITS, PLAIN_COMPUTE_LOGITS


def _class_targets() -> dict[str, str]:
    """``{class name: "module:Class"}`` for every vLLM and Spyre model class."""
    targets = {
        cls: f"vllm.model_executor.models.{module}:{cls}" for module, cls in _VLLM_MODELS.values()
    }
    targets.update({target.rpartition(":")[2]: target for target in spyre_models().values()})
    # vLLM 0.35 resolves LlamaForCausalLM to the Transformers backend, so the registry no
    # longer yields the native class the NATIVE_LLAMA A/B leg loads via model_class_overrides;
    # it still exists and its compute_logits is plain.
    targets.setdefault("LlamaForCausalLM", "vllm.model_executor.models.llama:LlamaForCausalLM")
    return targets


def _plain_call(hidden: str) -> str:
    return f"self.logits_processor(self.lm_head, {hidden})"


def is_plain_compute_logits(fn) -> bool:
    """Whether ``fn`` is exactly ``return self.logits_processor(self.lm_head, h)``,
    directly or through one local, with no decorator and no other parameter."""
    (node,) = ast.parse(textwrap.dedent(inspect.getsource(fn))).body
    if not isinstance(node, ast.FunctionDef) or node.decorator_list:
        return False
    args = node.args
    if (
        [a.arg for a in args.args][:1] != ["self"]
        or len(args.args) != 2
        or args.posonlyargs
        or args.vararg
        or args.kwonlyargs
        or args.kwarg
    ):
        return False
    expected = _plain_call(args.args[1].arg)
    body = [
        s
        for s in node.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))  # docstring
    ]
    match body:
        case [ast.Return(value=value)] if value is not None:
            return ast.unparse(value) == expected
        case [
            ast.Assign(targets=[ast.Name(id=name)], value=value),
            ast.Return(value=ast.Name(id=returned)),
        ]:
            return name == returned and ast.unparse(value) == expected
    return False


@pytest.mark.parametrize("name", sorted(PLAIN_COMPUTE_LOGITS))
def test_listed_class_has_the_plain_compute_logits(name: str) -> None:
    target = _class_targets().get(name)
    assert target is not None, f"{name} is no vLLM or Spyre model class; update the list"
    module_name, _, cls_name = target.partition(":")
    cls = getattr(importlib.import_module(module_name), cls_name)

    assert is_plain_compute_logits(cls.compute_logits), (
        f"{name}.compute_logits does more than call the logits processor: the device "
        "greedy path would skip it. Remove the class from PLAIN_COMPUTE_LOGITS."
    )


class _Plain:
    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)


class _PlainThroughLocal:
    def compute_logits(self, hidden_states):
        """Docstring."""
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits


class _SoftCapped:
    def compute_logits(self, hidden_states):
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits.tanh()


class _ExtraWork:
    def compute_logits(self, hidden_states):
        logits = self.logits_processor(self.lm_head, hidden_states)
        logits[:, 0] = float("-inf")
        return logits


class _OtherHead:
    def compute_logits(self, hidden_states):
        return self.logits_processor(self.other_head, hidden_states)


class _ExtraArgument:
    def compute_logits(self, hidden_states, skip_gather=False):
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=skip_gather)


@pytest.mark.parametrize(
    ("cls", "plain"),
    [
        (_Plain, True),
        (_PlainThroughLocal, True),
        (_SoftCapped, False),
        (_ExtraWork, False),
        (_OtherHead, False),
        (_ExtraArgument, False),
    ],
)
def test_the_check_accepts_only_the_plain_call(cls: type, plain: bool) -> None:
    assert is_plain_compute_logits(cls.compute_logits) is plain


def _assigned_name(target) -> str | None:
    """The variable an assignment target writes to: ``x`` for ``x``, ``x[i]``, ``x.a[i]``."""
    while isinstance(target, (ast.Subscript, ast.Attribute, ast.Starred)):
        target = target.value
    return target.id if isinstance(target, ast.Name) else None


def is_suppressing_delegate(fn) -> bool:
    """Whether ``fn`` is ``logits = self.language_model.compute_logits(h)``, one ``if`` whose
    only change to ``logits`` is an ``index_fill_`` with -inf under a test that reads
    ``self._suppress_token_ids``, then ``return logits``: what the device path reproduces."""
    (node,) = ast.parse(textwrap.dedent(inspect.getsource(fn))).body
    if not isinstance(node, ast.FunctionDef) or node.decorator_list or len(node.args.args) != 2:
        return False
    hidden = node.args.args[1].arg
    body = [
        s
        for s in node.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))  # docstring
    ]
    match body:
        case [
            ast.Assign(targets=[ast.Name(id=name)], value=value),
            ast.If(test=test, body=if_body, orelse=[]),
            ast.Return(value=ast.Name(id=returned)),
        ]:
            pass
        case _:
            return False
    if name != returned or ast.unparse(value) != f"self.language_model.compute_logits({hidden})":
        return False
    if "self._suppress_token_ids" not in ast.unparse(test):
        return False
    inner = ast.Module(body=if_body, type_ignores=[])
    targets = [
        t
        for n in ast.walk(inner)
        for t in (n.targets if isinstance(n, ast.Assign) else [getattr(n, "target", None)])
        if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign))
    ]
    if any(_assigned_name(t) == name for t in targets):
        return False  # logits rebound, or changed in place through an item or attribute
    uses = [
        n
        for n in ast.walk(inner)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == name
    ]
    return (
        len(uses) == 1
        and uses[0].func.attr == "index_fill_"
        and len(uses[0].args) == 3
        and ast.unparse(uses[0].args[2]).replace(" ", "") in ("-float('inf')", '-float("inf")')
    )


@pytest.mark.parametrize("name", sorted(DELEGATING_COMPUTE_LOGITS))
def test_listed_wrapper_delegates_and_only_suppresses(name: str) -> None:
    target = _class_targets().get(name)
    assert target is not None, f"{name} is no vLLM or Spyre model class; update the list"
    module_name, _, cls_name = target.partition(":")
    cls = getattr(importlib.import_module(module_name), cls_name)

    assert is_suppressing_delegate(cls.compute_logits), (
        f"{name}.compute_logits does more than its language model's logits and the "
        "suppress_tokens fill: remove it from DELEGATING_COMPUTE_LOGITS."
    )


class _Suppressing:
    def compute_logits(self, hidden_states):
        logits = self.language_model.compute_logits(hidden_states)
        if logits is not None and self._suppress_token_ids:
            idx = self._cache()
            logits.index_fill_(1, idx, -float("inf"))
        return logits


class _SuppressingAndScaling:
    def compute_logits(self, hidden_states):
        logits = self.language_model.compute_logits(hidden_states)
        if logits is not None and self._suppress_token_ids:
            logits.index_fill_(1, self._idx, -float("inf"))
            logits.mul_(2)
        return logits


class _SuppressingAndRebinding:
    def compute_logits(self, hidden_states):
        logits = self.language_model.compute_logits(hidden_states)
        if logits is not None and self._suppress_token_ids:
            logits.index_fill_(1, self._idx, -float("inf"))
            logits = logits * 2
        return logits


@pytest.mark.parametrize(
    ("cls", "ok"),
    [
        (_Suppressing, True),
        (_SuppressingAndScaling, False),
        (_SuppressingAndRebinding, False),
        (_Plain, False),
    ],
)
def test_the_delegate_check_accepts_only_the_suppress_fill(cls: type, ok: bool) -> None:
    assert is_suppressing_delegate(cls.compute_logits) is ok
