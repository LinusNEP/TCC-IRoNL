import filecmp
import os

import pytest

from tcc_ironl import DestinationResolver, config
from tcc_ironl.config import get, resolve_api_key

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def resolver():
    return DestinationResolver(config.default_config_path(), use_embeddings=False)


@pytest.mark.parametrize("phrase,slug,how", [
    ("kitchen", "kitchen", "exact"),
    ("the restroom", "toilet", "exact"),
    ("secretary office", "secretary_office", "exact"),
    ("lab assistant", "lab_assistance_office", "exact"),
])
def test_exact(resolver, phrase, slug, how):
    assert resolver.resolve(phrase) == (slug, how)


@pytest.mark.parametrize("phrase,slug", [("kitchn", "kitchen"), ("Secretary's office", "secretary_office")])
def test_fuzzy(resolver, phrase, slug):
    got, how = resolver.resolve(phrase)
    assert got == slug and how.startswith("fuzzy:")


def test_not_found(resolver):
    assert resolver.resolve("the moon") == (None, "not_found")


def test_dict_source():
    r = DestinationResolver({"destinations": {"dock": {"coords": {"x": 1, "y": 2, "z": 0}}}}, use_embeddings=False)
    assert r.resolve("dock") == ("dock", "exact")
    assert r.coords["dock"]["y"] == 2


@pytest.mark.parametrize("name", ["config.yaml", "action_dictionary.json"])
def test_bundled_data_matches_ros_config(name):
    ros_file = os.path.join(REPO, "tcc_ros", "config", name)
    assert filecmp.cmp(config.data_path(name), ros_file, shallow=False), (
        f"tcc_ironl/data/{name} differs from tcc_ros/config/{name}. Edit the tcc_ros file, then copy it: "
        f"cp tcc_ros/config/{name} tcc_ironl/data/{name}")


def test_get_slash_keys():
    cfg = config.load_config()
    assert get(cfg, "models/llm_provider") in config.API_KEY_ENV
    assert get(cfg, "/speeds/maximum_speed") == 1.0
    assert get(cfg, "models/missing", "x") == "x"


def test_resolve_api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    assert resolve_api_key("claude") == "env-key"
    assert resolve_api_key("claude", "cfg-key") == "cfg-key"
    assert resolve_api_key("llama.cpp") is None
    with pytest.raises(ValueError):
        resolve_api_key("nope")
