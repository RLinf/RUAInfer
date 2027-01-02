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

"""Run the Lento GPU stack behind the public role protocols."""

import argparse
import os
import signal
import tempfile
import threading
from contextlib import ExitStack
from http.server import ThreadingHTTPServer


def _prepare_peers(torch):
    """Establish allocator peer mappings before the first graph allocation."""
    if torch.cuda.device_count() != 8:
        raise RuntimeError("Ultrafast Lento requires eight visible GPUs")
    buffers = [torch.zeros(1024, device=rank) for rank in range(8)]
    for rank, target in enumerate(buffers):
        with torch.cuda.device(rank):
            for peer, source in enumerate(buffers):
                if rank == peer:
                    continue
                if not torch.cuda.can_device_access_peer(rank, peer):
                    raise RuntimeError(f"GPU {rank} cannot access GPU {peer}")
                target.copy_(source)
    for rank in range(8):
        torch.cuda.synchronize(rank)


def _load_runtime(launcher, stack):
    # Adapted from Ultrafast-Embodied RUA/Lento-1.0 runtime/engine/server.py
    # (582229304b28, Apache-2.0). Use the accelerated model initialization
    # independently of the integrated client, preview and private RPC routes.
    from gap_rope import prepare
    from prefill.runtime import OptimizedRuntime

    server = launcher.server

    class EngineRuntime(server.Runtime):
        def __init__(self):
            self.integrated = self.recorder = None
            self.model = launcher.TargetPlanner(context=65280, capacity=8192)
            stack.callback(self.model.close)
            grounder = server.Points()
            stack.callback(grounder.close)
            self.seg = server.Map()
            stack.callback(self.seg.adapter.close)
            self.observer = self.model.observer_engine(priority=-1)
            stack.callback(self.observer.close)
            self.observer.buckets = (
                1536,
                1792,
                2048,
                2304,
                2560,
                2816,
                3072,
                4096,
                8192,
            )
            chunks = range(
                server.CHUNK - server.BUCKET + server.BLOCK,
                server.CHUNK + 1,
                server.BLOCK,
            )
            self.rolling = server.Rolling(self.model, window=56832, chunks=chunks)
            prepare(self.model, 16)
            prepare(self.observer, self.observer.grid_side)
            self.shared = server.Shared(self.seg, grounder)
            self.log = stack.enter_context(
                (server.WORK / "requests.jsonl").open("x", buffering=1)
            )
            self.a800 = OptimizedRuntime(self)
            self.warmup()
            self.rolling.warm_chunk()
            self.a800.prepare_molmo()

    return EngineRuntime()


def main():
    """Start three data listeners after warmup, leaving the manifest to RUAInfer."""
    parser = argparse.ArgumentParser()
    for flag in ("--port", "--grounder-port", "--segmenter-port"):
        parser.add_argument(flag, type=int, required=True)
    args = parser.parse_args()
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    from ruainfer.orchestrator.supervisor import watch_parent_death

    watch_parent_death(stop.set)
    with ExitStack() as stack:
        os.environ["WORK"] = stack.enter_context(
            tempfile.TemporaryDirectory(prefix="ultrafast-")
        )
        # This revision gates importing its optimized planner on this flag.
        os.environ.update(LENTO_INTEGRATED="1", LENTO_A800_OPT="1", OBSERVER_X07="1")
        import launcher

        del os.environ["LENTO_INTEGRATED"]
        server = launcher.server
        _prepare_peers(server.torch)
        server.get_default_shm_store()
        rt = _load_runtime(launcher, stack)
        if stop.is_set():
            return
        stack.enter_context(
            server.LocalGrounderGateway(
                server.Grounder(rt), host=server.HOST, port=args.grounder_port
            )
        )
        stack.enter_context(
            server.segmenter_gateway(
                server.Segmenter(rt), host=server.HOST, port=args.segmenter_port
            )
        )
        chat = stack.enter_context(
            ThreadingHTTPServer((server.HOST, args.port), server.ChatHandler)
        )
        chat.runtime = rt
        thread = threading.Thread(target=chat.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join)
        stack.callback(chat.shutdown)
        stop.wait()


if __name__ == "__main__":
    main()
