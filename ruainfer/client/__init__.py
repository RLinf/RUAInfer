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

"""Standalone zero-GPU Python client SDK for RUAInfer Protocol v1."""

from ruainfer.client.discovery import RUAInferClient, fetch_manifest
from ruainfer.client.roles import (
    AMActorClient,
    CustomRoleClient,
    GrounderClient,
    SegmenterClient,
)
from ruainfer.client.session import ObservationClient, SessionControlClient

__all__ = [
    "AMActorClient",
    "CustomRoleClient",
    "GrounderClient",
    "ObservationClient",
    "SessionControlClient",
    "RUAInferClient",
    "SegmenterClient",
    "fetch_manifest",
]
