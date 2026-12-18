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

"""Unit tests for ``ruainfer.utils`` logging and RPC exports."""

from __future__ import annotations

import ruainfer.utils
from ruainfer.orchestrator.launcher import _ManifestRequestHandler
from ruainfer.utils import RpcClient, RpcServer, get_logger
from ruainfer.utils.rpc.rpc import _RpcHttpRequestHandler, _TcpRpcHttpRequestHandler


def test_utils_exports_and_logger() -> None:
    logger = get_logger("rpc_test")
    assert logger.name == "ruainfer.rpc_test"
    assert RpcClient is ruainfer.utils.rpc.RpcClient
    assert RpcServer is ruainfer.utils.rpc.RpcServer


def test_tcp_http_servers_enable_tcp_nodelay() -> None:
    assert _TcpRpcHttpRequestHandler.disable_nagle_algorithm is True
    assert _ManifestRequestHandler.disable_nagle_algorithm is True
    assert _RpcHttpRequestHandler.disable_nagle_algorithm is False

    srv = RpcServer(role="test", host="127.0.0.1", port=0)
    srv.register("ping", lambda: {"ok": True})
    srv.start()
    try:
        assert srv._httpd is not None
        assert srv._httpd.RequestHandlerClass is _TcpRpcHttpRequestHandler
        with RpcClient(srv.url) as client:
            assert client.call("ping") == {"ok": True}
            assert client.call("ping") == {"ok": True}
    finally:
        srv.stop()
