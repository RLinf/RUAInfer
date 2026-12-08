# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Preflight and bench scripts must send one prompt to ``segmenter.segment``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[3]


def _load(relpath: str) -> Any:
    path = _ROOT / relpath
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _ContractSegmenterClient:
    """Fake client enforcing the segmenter's one-prompt ``segment`` contract."""

    def __init__(self, endpoint: str, **kwargs: Any) -> None:
        del endpoint, kwargs

    def __enter__(self) -> _ContractSegmenterClient:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def health(self) -> dict[str, Any]:
        return {"ok": True}

    def describe(self) -> dict[str, Any]:
        return {"role": "segmenter"}

    def perceive(self, observation_id: str, frames: list[Any]) -> SimpleNamespace:
        del frames
        return SimpleNamespace(observation_id=observation_id, masks=[], boxes_xyxy=[])

    def segment(
        self,
        image: Any,
        *,
        text_prompt: str | None = None,
        point_xy: list[float] | None = None,
    ) -> SimpleNamespace:
        del image
        if (text_prompt is not None) == (point_xy is not None):
            raise ValueError("provide exactly one of text_prompt or point_xy")
        return SimpleNamespace(found=True, masks=[object()])


def test_preflight_check_segmenter(monkeypatch: pytest.MonkeyPatch) -> None:
    preflight = _load("scripts/preflight/preflight_stack.py")
    monkeypatch.setattr(preflight, "SegmenterClient", _ContractSegmenterClient)
    report = preflight.check_segmenter("http://segmenter.invalid")
    assert report["status"] == "passed"
    assert report["passed_checks"] == report["total_checks"] == 4


def test_bench_segmenter(monkeypatch: pytest.MonkeyPatch) -> None:
    bench = _load("benchmarks/inference/bench_perception.py")
    monkeypatch.setattr(bench, "SegmenterClient", _ContractSegmenterClient)
    result = bench.bench_segmenter("http://segmenter.invalid", runs=2, warmup=1)
    assert result["segment_prompt"]["p50_ms"] >= 0.0
