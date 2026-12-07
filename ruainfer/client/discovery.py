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

"""Service manifest discovery and unified ``RUAInferClient``."""

from __future__ import annotations

import urllib.parse
from collections.abc import Mapping
from typing import Any, Literal

import httpx

from ruainfer.client.roles import (
    AMActorClient,
    CustomRoleClient,
    GrounderClient,
    SegmenterClient,
)
from ruainfer.client.session import ObservationClient, SessionControlClient
from ruainfer.core.errors import ManifestError, RoleNotFoundError
from ruainfer.core.manifest import MANIFEST_PATH, RoleEndpoint, StackManifest
from ruainfer.core.roles import ModelRole, default_protocol_for_role, parse_role
from ruainfer.utils.rpc.rpc import DEFAULT_TIMEOUT_S, RpcClient, is_same_host_url


def fetch_manifest(url: str, *, timeout_s: float = 10.0) -> StackManifest:
    """Fetch and parse ``GET /v1/ruainfer/manifest`` from a RUAInfer gateway.

    Args:
        url: Base gateway URL (e.g. ``http://127.0.0.1:8080``) or full manifest URL.
        timeout_s: Request timeout in seconds.

    Returns:
        Parsed StackManifest.

    Raises:
        ManifestError: If fetching or parsing the manifest fails.
    """
    base = url.rstrip("/")
    target = base if base.endswith(MANIFEST_PATH) else f"{base}{MANIFEST_PATH}"
    same_host = is_same_host_url(target)
    try:
        with httpx.Client(timeout=timeout_s, trust_env=not same_host) as client:
            resp = client.get(target)
            resp.raise_for_status()
            return StackManifest.from_dict(resp.json())
    except ManifestError:
        raise
    except Exception as exc:
        raise ManifestError(f"failed to fetch manifest from {target}: {exc}") from exc


class RUAInferClient:
    """High-level zero-GPU client for interacting with all roles in a stack."""

    def __init__(
        self,
        manifest: StackManifest,
        *,
        gateway_url: str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        codec: Literal["auto", "msgpack", "json"] = "auto",
        enable_shm: bool | None = None,
    ) -> None:
        self._manifest = manifest
        self._gateway_url = gateway_url.rstrip("/") if gateway_url else None
        self._timeout_s = float(timeout_s)
        self._codec = codec
        self._enable_shm = enable_shm
        self._rpc_clients: dict[str, RpcClient] = {}
        self._role_clients: dict[str, Any] = {}
        self._obs_client: ObservationClient | None = None
        self._session_client: SessionControlClient | None = None

    @classmethod
    def from_manifest(
        cls,
        manifest: StackManifest,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        codec: Literal["auto", "msgpack", "json"] = "auto",
        enable_shm: bool | None = None,
    ) -> RUAInferClient:
        """Create a client directly from an in-memory ``StackManifest``."""
        return cls(
            manifest,
            timeout_s=timeout_s,
            codec=codec,
            enable_shm=enable_shm,
        )

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        role_overrides: Mapping[str, str | RoleEndpoint] | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        codec: Literal["auto", "msgpack", "json"] = "auto",
        enable_shm: bool | None = None,
    ) -> RUAInferClient:
        """Discover endpoints via ``GET /v1/ruainfer/manifest`` and build a client."""
        manifest = fetch_manifest(url, timeout_s=min(timeout_s, 10.0))
        if role_overrides:
            roles = dict(manifest.roles)
            for role_name, override in role_overrides.items():
                role = parse_role(role_name)
                if isinstance(override, RoleEndpoint):
                    roles[role.value] = override
                else:
                    roles[role.value] = RoleEndpoint(
                        url=override,
                        protocol=default_protocol_for_role(role).value,
                    )
            manifest = StackManifest(
                protocol_version=manifest.protocol_version,
                stack=manifest.stack,
                hardware=manifest.hardware,
                roles=roles,
                extra=dict(manifest.extra),
            )
        parsed = urllib.parse.urlsplit(url)
        gw_base = (
            f"{parsed.scheme}://{parsed.netloc}"
            if parsed.scheme and parsed.netloc
            else url
        )
        return cls(
            manifest,
            gateway_url=gw_base,
            timeout_s=timeout_s,
            codec=codec,
            enable_shm=enable_shm,
        )

    @classmethod
    def from_urls(
        cls,
        *,
        planner_url: str | None = None,
        observer_url: str | None = None,
        grounder_url: str | None = None,
        segmenter_url: str | None = None,
        am_actor_url: str | None = None,
        custom_url: str | None = None,
        stack: str = "direct",
        hardware: str = "unknown",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        codec: Literal["auto", "msgpack", "json"] = "auto",
        enable_shm: bool | None = None,
    ) -> RUAInferClient:
        """Create a client from explicit per-role URLs without a manifest server."""
        mapping = {
            ModelRole.PLANNER: planner_url,
            ModelRole.OBSERVER: observer_url,
            ModelRole.GROUNDER: grounder_url,
            ModelRole.SEGMENTER: segmenter_url,
            ModelRole.AM_ACTOR: am_actor_url,
            ModelRole.CUSTOM: custom_url,
        }
        roles: dict[str, RoleEndpoint] = {}
        for role, url in mapping.items():
            if url:
                roles[role.value] = RoleEndpoint(
                    url=url,
                    protocol=default_protocol_for_role(role).value,
                )
        return cls(
            StackManifest(stack=stack, hardware=hardware, roles=roles),
            timeout_s=timeout_s,
            codec=codec,
            enable_shm=enable_shm,
        )

    @property
    def manifest(self) -> StackManifest:
        """Return the resolved ``StackManifest``."""
        return self._manifest

    def has_role(self, role: ModelRole | str) -> bool:
        """Return True if ``role`` is configured in the manifest."""
        return self._manifest.get_role(role) is not None

    def get_endpoint(self, role: ModelRole | str) -> RoleEndpoint | None:
        """Return the ``RoleEndpoint`` for ``role`` if configured."""
        return self._manifest.get_role(role)

    @property
    def planner_url(self) -> str | None:
        """Return the OpenAI HTTP base URL for the ``planner`` role if configured."""
        ep = self._manifest.get_role(ModelRole.PLANNER)
        return ep.url if ep is not None else None

    @property
    def observer_url(self) -> str | None:
        """Return the OpenAI HTTP base URL for the ``observer`` role if configured."""
        ep = self._manifest.get_role(ModelRole.OBSERVER)
        return ep.url if ep is not None else None

    def _get_rpc_client(self, role: ModelRole) -> RpcClient:
        endpoint = self._manifest.require_role(role)
        cached = self._rpc_clients.get(role.value)
        if cached is None:
            cached = RpcClient(
                endpoint.url,
                timeout_s=self._timeout_s,
                codec=self._codec,
                enable_shm=self._enable_shm,
            )
            self._rpc_clients[role.value] = cached
        return cached

    @property
    def observations(self) -> ObservationClient:
        """Return ``ObservationClient`` bound to the gateway control plane."""
        if self._obs_client is None:
            if not self._gateway_url:
                raise ManifestError(
                    "ObservationClient requires RUAInferClient.from_url(...) with a gateway URL"
                )
            self._obs_client = ObservationClient(
                self._gateway_url,
                timeout_s=self._timeout_s,
                prefer_msgpack=self._codec != "json",
                allow_shm=self._enable_shm,
            )
        return self._obs_client

    @property
    def sessions(self) -> SessionControlClient:
        """Return ``SessionControlClient`` bound to the gateway control plane."""
        if self._session_client is None:
            if not self._gateway_url:
                raise ManifestError(
                    "SessionControlClient requires RUAInferClient.from_url(...) with a gateway URL"
                )
            self._session_client = SessionControlClient(
                self._gateway_url,
                timeout_s=self._timeout_s,
                prefer_msgpack=self._codec != "json",
                allow_shm=self._enable_shm,
            )
        return self._session_client

    @property
    def grounder(self) -> GrounderClient:
        """Return the ``GrounderClient`` for this stack."""
        key = ModelRole.GROUNDER.value
        if key not in self._role_clients:
            self._role_clients[key] = GrounderClient(
                self._get_rpc_client(ModelRole.GROUNDER)
            )
        return self._role_clients[key]

    @property
    def segmenter(self) -> SegmenterClient:
        """Return the ``SegmenterClient`` for this stack."""
        key = ModelRole.SEGMENTER.value
        if key not in self._role_clients:
            self._role_clients[key] = SegmenterClient(
                self._get_rpc_client(ModelRole.SEGMENTER)
            )
        return self._role_clients[key]

    @property
    def am_actor(self) -> AMActorClient:
        """Return the ``AMActorClient`` for this stack."""
        key = ModelRole.AM_ACTOR.value
        if key not in self._role_clients:
            self._role_clients[key] = AMActorClient(
                self._get_rpc_client(ModelRole.AM_ACTOR)
            )
        return self._role_clients[key]

    @property
    def custom(self) -> CustomRoleClient:
        """Return the ``CustomRoleClient`` for this stack."""
        key = ModelRole.CUSTOM.value
        if key not in self._role_clients:
            self._role_clients[key] = CustomRoleClient(
                self._get_rpc_client(ModelRole.CUSTOM)
            )
        return self._role_clients[key]

    def evict_kv(
        self,
        role: ModelRole | str = ModelRole.PLANNER,
        *,
        episode_id: str | None = None,
        turn: int | None = None,
    ) -> dict[str, Any]:
        """Request optional KV-cache round eviction on an OpenAI HTTP role."""
        parsed = parse_role(role)
        endpoint = self._manifest.require_role(parsed)
        url = f"{endpoint.url.rstrip('/')}/v1/ruainfer/evict"
        payload: dict[str, Any] = {}
        if episode_id is not None:
            payload["episode_id"] = episode_id
        if turn is not None:
            payload["turn"] = turn
        same_host = is_same_host_url(url)
        with httpx.Client(timeout=self._timeout_s, trust_env=not same_host) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return dict(data) if isinstance(data, Mapping) else {"ok": True}

    def health(self) -> dict[str, Any]:
        """Check ``/health`` across all configured role endpoints."""
        results: dict[str, Any] = {}
        for role_name, endpoint in self._manifest.roles.items():
            role = parse_role(role_name)
            try:
                if role in {ModelRole.PLANNER, ModelRole.OBSERVER}:
                    base = endpoint.url.rstrip("/")
                    if base.endswith("/v1"):
                        base = base[:-3]
                    same_host = is_same_host_url(base)
                    with httpx.Client(
                        timeout=min(self._timeout_s, 5.0), trust_env=not same_host
                    ) as client:
                        resp = client.get(f"{base}/health")
                        results[role_name] = {
                            "ok": resp.status_code == 200,
                            "status_code": resp.status_code,
                        }
                else:
                    results[role_name] = self._get_rpc_client(role).health(
                        timeout_s=min(self._timeout_s, 5.0)
                    )
            except RoleNotFoundError:
                results[role_name] = {"ok": False, "error": "missing"}
            except Exception as exc:
                results[role_name] = {"ok": False, "error": str(exc)}
        return results

    def close(self) -> None:
        """Close all cached RPC transports."""
        for rpc in self._rpc_clients.values():
            rpc.close()
        self._rpc_clients.clear()
        self._role_clients.clear()
        if self._obs_client is not None:
            self._obs_client.close()
            self._obs_client = None
        if self._session_client is not None:
            self._session_client.close()
            self._session_client = None

    def __enter__(self) -> RUAInferClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
