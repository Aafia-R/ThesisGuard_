"""
Credential and endpoint resolution for provider adapters.

Keys are looked up by the VARIABLE NAME declared in config/ai.toml
(`api_key_env`), from the process environment first and then from `.env`.
Values are never logged, never included in error messages or diagnostics,
and only read for providers that are actually used.
"""

import ipaddress
import os
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

from backend.ai.errors import AITaskNotConfiguredError
from backend.shared.ai_catalog import ProviderConfig


class MissingCredentialError(AITaskNotConfiguredError):
    """A provider in use has no key. The message names the variable only."""


def credential_environment(env_file: Path | str | None = None) -> dict[str, str]:
    """Process environment over `.env` values (the environment wins). THESISGUARD_ENV_FILE="" skips the file."""
    if env_file is None:
        env_file = os.environ.get("THESISGUARD_ENV_FILE", ".env")
    path = Path(env_file) if env_file else None
    file_values = {k: v for k, v in dotenv_values(path).items() if v is not None} if path and path.is_file() else {}
    return {**file_values, **os.environ}


def resolve_api_key(config: ProviderConfig, environ: Mapping[str, str]) -> str | None:
    if config.auth == "none":
        return None
    value = environ.get(config.api_key_env, "") or ""
    if not value.strip():
        raise MissingCredentialError(f"environment variable {config.api_key_env} is not set")
    return value.strip()


def resolve_base_url(config: ProviderConfig, environ: Mapping[str, str]) -> str:
    if config.base_url:
        return config.base_url
    if config.base_url_env and (environ.get(config.base_url_env) or "").strip():
        return environ[config.base_url_env].strip()
    return config.default_base_url


def is_loopback_url(url: str) -> bool:
    """
    True only for an http(s) URL whose host is a LITERAL loopback address:
    an IPv4 address in 127.0.0.0/8 or exactly the IPv6 address ::1.

    Names are refused, "localhost" included: what a name resolves to is
    decided by the hosts file and the resolver, not by this check. IPv4-
    mapped forms (::ffff:127.0.0.1) are refused too. Loopback is a NETWORK
    boundary (the request cannot leave this machine), not a privacy
    guarantee for whatever listens on that port; the adapter additionally
    ignores proxy settings and refuses redirects (openai_compatible.py).
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        return False
    try:
        address = ipaddress.ip_address(parts.hostname or "")
    except ValueError:
        return False
    if address.version == 4:
        return address in ipaddress.ip_network("127.0.0.0/8")
    return address == ipaddress.IPv6Address("::1")
