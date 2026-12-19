"""config/ai.toml is validated strictly: a silently ignored fact could weaken policy."""

import copy
import tomllib

import pytest

from backend.shared.ai_catalog import DEFAULT_CATALOG_PATH, CatalogError, load_catalog, parse_catalog


def raw():
    with DEFAULT_CATALOG_PATH.open("rb") as file:
        return tomllib.load(file)


def test_shipped_catalog_is_valid_and_dated():
    catalog = load_catalog()
    assert {"fake", "ollama_local", "gemini_free", "groq_free"} <= set(catalog.destinations)
    for destination in catalog.destinations.values():
        if destination.kind != "test":
            assert destination.terms_url and destination.terms_checked is not None
    assert catalog.destinations["groq_free"].trains_on_data == "unknown"     # stays unknown
    assert catalog.destinations["gemini_free"].trains_on_data is True
    assert catalog.destinations["ollama_local"].requires_verified_local_endpoint is True


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d["destinations"]["gemini_free"].update(trains=False), "unknown key"),
    (lambda d: d["destinations"]["gemini_free"].pop("human_review"), "missing key"),
    (lambda d: d["destinations"]["groq_free"].update(trains_on_data="maybe"), "true, false or"),
    (lambda d: d["destinations"]["groq_free"].update(retention="forever"), "retention"),
    (lambda d: d["destinations"]["gemini_free"].update(terms_checked=""), "terms_checked"),
    (lambda d: d["destinations"]["gemini_free"].update(terms_url=""), "terms_url"),
    (lambda d: d["destinations"]["gemini_free"].update(zero_data_retention_enabled=True), "cannot be true"),
    (lambda d: d["models"]["fake/structured"].update(structured_output="xml"), "structured_output"),
    (lambda d: d["models"]["fake/structured"].update(destination="nowhere"), "unknown destination"),
    (lambda d: d["models"]["fake/structured"].update(max_output_tokens=0), "positive integer"),
    (lambda d: d["profiles"]["default"].update(mystery=["synthetic"]), "unknown destination"),
    (lambda d: d["profiles"]["default"].update(fake=["top_secret"]), "unknown data class"),
    (lambda d: d["profiles"].pop("default"), "'default' profile"),
    (lambda d: d.update(extra_section={}), "unknown top-level"),
])
def test_invalid_catalogs_are_rejected(mutate, message):
    data = copy.deepcopy(raw())
    mutate(data)
    with pytest.raises(CatalogError, match=message):
        parse_catalog(data)


def test_unreadable_catalog_is_an_error(tmp_path):
    bad = tmp_path / "ai.toml"
    bad.write_text("this is = = not toml")
    with pytest.raises(CatalogError, match="not valid TOML"):
        load_catalog(bad)
    with pytest.raises(CatalogError, match="not found"):
        load_catalog(tmp_path / "missing.toml")
