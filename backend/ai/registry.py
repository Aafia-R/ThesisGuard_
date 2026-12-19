"""
Lazy provider registry: builds a provider adapter from the catalog's
`[providers.*]` configuration the first time a task needs it.

That is what lets ThesisGuard start without AI credentials: a key is only
read (by name, see credentials.py) for providers that are actually used.

Mock mode (tests, `selfcheck --mock`): pass `transport=` (an
httpx.MockTransport) and `placeholder_credentials=True`. A placeholder
credential is ONLY accepted together with an injected transport, so a
placeholder can never reach a real endpoint, and `require_injected_transport`
makes building a network-capable adapter an error.
"""

from collections.abc import Callable, Mapping

from backend.ai.credentials import resolve_api_key, resolve_base_url
from backend.ai.errors import AITaskNotConfiguredError
from backend.ai.providers.base import AIProvider
from backend.ai.providers.fake import FakeProvider
from backend.shared.ai_catalog import AICatalog

PLACEHOLDER_CREDENTIAL = "mock-placeholder-credential"


class ProviderRegistry:
    def __init__(self, catalog: AICatalog | None = None, *,
                 overrides: Mapping[str, Callable[[], AIProvider]] | None = None,
                 environ: Mapping[str, str] | None = None,
                 transport=None,
                 placeholder_credentials: bool = False,
                 require_injected_transport: bool = False):
        if placeholder_credentials and transport is None:
            raise ValueError("placeholder credentials require an injected (mock) transport")
        self.catalog = catalog
        self._overrides = dict(overrides or {})
        self._environ = environ if environ is not None else {}
        self._transport = transport
        self._placeholder = placeholder_credentials
        self._require_injected = require_injected_transport
        self._instances: dict[str, AIProvider] = {}

    def has_adapter(self, provider_name: str) -> bool:
        if provider_name in self._overrides:
            return True
        config = self.catalog.providers.get(provider_name) if self.catalog else None
        return config is not None and config.adapter in ("fake", "demo", "openai_compatible")

    def get(self, provider_name: str) -> AIProvider:
        if provider_name not in self._instances:
            self._instances[provider_name] = self._build(provider_name)
        return self._instances[provider_name]

    def _build(self, provider_name: str) -> AIProvider:
        if provider_name in self._overrides:
            return self._overrides[provider_name]()

        config = self.catalog.providers.get(provider_name) if self.catalog else None
        if config is None:
            raise AITaskNotConfiguredError(f"no provider configuration for {provider_name!r}")

        if config.adapter == "fake":
            return FakeProvider()

        if config.adapter == "demo":
            # Keyless offline demo (sample thesis); sends nothing anywhere.
            from backend.ai.providers.demo import DemoProvider
            return DemoProvider()

        if config.adapter == "openai_compatible":
            if self._require_injected and self._transport is None:
                raise RuntimeError("refusing to build a network-capable adapter in mock-only mode")
            # Imported lazily: httpx is only needed when a real adapter is used.
            from backend.ai.providers.openai_compatible import OpenAICompatibleProvider

            api_key = (
                (PLACEHOLDER_CREDENTIAL if config.auth == "bearer" else None)
                if self._placeholder else resolve_api_key(config, self._environ)
            )
            return OpenAICompatibleProvider(
                name=provider_name, config=config,
                base_url=resolve_base_url(config, self._environ),
                api_key=api_key, transport=self._transport,
            )

        raise AITaskNotConfiguredError(f"no adapter implemented for {config.adapter!r}")

    def close(self) -> None:
        for provider in self._instances.values():
            close = getattr(provider, "close", None)
            if close:
                close()
        self._instances.clear()
