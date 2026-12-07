# Security Policy

## Scope

RUAInfer exposes OpenAI-compatible HTTP endpoints, role-based RPC endpoints (`grounder.*`, `segmenter.*`, `am_actor.*`, `custom.*`), and optional same-host `/dev/shm` shared-memory transport for numpy frames and masks.

## Supported Versions

| Version | Supported |
|---|---|
| `main` (`0.1.x`) | Active support |

## Deployment Guidance

- **Network isolation**: `ruainfer serve` binds loopback (`127.0.0.1`) by default. When exposing role servers across a LAN or cluster, run behind authenticated reverse proxies or trusted node networks.
- **Shared memory (`/dev/shm`)**: `/dev/shm` transport is strictly intended for same-host collocated clients and workers; validate permissions on `/dev/shm` and `/tmp/ruainfer-mps` in multi-tenant environments.

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories (`Security -> Advisories -> Report a vulnerability`) rather than opening a public issue. Include reproduction steps, affected files/versions, and potential impact.
