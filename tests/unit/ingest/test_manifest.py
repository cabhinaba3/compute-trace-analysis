"""Tests for option types in YAML and TOML manifests."""

from __future__ import annotations

import pathlib

import pytest

from cta.ingest import manifest


@pytest.mark.parametrize(
    ("suffix", "contents"),
    [
        ("yaml", 'groups: []\nconfig: {allow_missing_gates: "false"}'),
        ("toml", 'groups = []\n[config]\nallow_missing_gates = "false"'),
        ("yaml", "groups: []\nconfig: {allow_missing_gates: 1}"),
    ],
)
def test_allow_missing_gates_rejects_non_booleans(
    tmp_path: pathlib.Path, suffix: str, contents: str
) -> None:
    path = tmp_path / f"sweep.{suffix}"
    path.write_text(contents)
    with pytest.raises(
        ValueError, match="allow_missing_gates must be a boolean, got"
    ):
        manifest.load_manifest(path)


@pytest.mark.parametrize(
    ("contents", "expected"),
    [
        ("groups: []", False),
        ("groups: []\nconfig: {allow_missing_gates: null}", False),
        ("groups: []\nconfig: {allow_missing_gates: false}", False),
        ("groups: []\nconfig: {allow_missing_gates: true}", True),
    ],
)
def test_allow_missing_gates_keeps_boolean_values(
    tmp_path: pathlib.Path, contents: str, expected: bool
) -> None:
    path = tmp_path / "sweep.yaml"
    path.write_text(contents)
    _, config = manifest.load_manifest(path)
    assert config.allow_missing_gates is expected


@pytest.mark.parametrize(
    ("contents", "error"),
    [
        ("groups: [", "YAML"),
        ("groups:", "groups"),
        ("groups: {}", "groups"),
        ("groups: [null]", r"groups\[0\]"),
        ("groups: [wrong]", r"groups\[0\]"),
        ("groups: []\nconfig: []", "config"),
        ("groups: []\nconfig: {gates: wrong}", "config.gates"),
        ("groups: []\nconfig: {ranks: [null]}", "config.ranks"),
        ("groups: []\nconfig: {devices: 1}", "config.devices"),
        ("groups: []\nconfig: {aspects: false}", "config.aspects"),
        ("groups: []\nconfig: {cache_dir: []}", "config.cache_dir"),
        ("groups: []\nconfig: {warmup_steps: []}", "config.warmup_steps"),
        ("groups: []\nconfig: {alpha: {}}", "config.alpha"),
        ("groups: [{tags: false}]", r"groups\[0\].tags"),
        ("groups: [{trials: 3}]", r"groups\[0\].trials"),
    ],
)
def test_malformed_manifest_reports_value_error(
    tmp_path: pathlib.Path, contents: str, error: str
) -> None:
    path = tmp_path / "malformed.yaml"
    path.write_text(contents)
    with pytest.raises(ValueError, match=error):
        manifest.load_manifest(path)


@pytest.mark.parametrize(
    ("contents", "key"),
    [
        ('groups = []\nconfig = {gates = "wrong"}', "config.gates"),
        ("groups = []\nconfig = {ranks = 1}", "config.ranks"),
        ("groups = []\nconfig = {devices = [false, {}]}", "config.devices"),
    ],
)
def test_malformed_toml_manifest_reports_key(
    tmp_path: pathlib.Path, contents: str, key: str
) -> None:
    path = tmp_path / "malformed.toml"
    path.write_text(contents)
    with pytest.raises(ValueError, match=key):
        manifest.load_manifest(path)


def test_valid_manifest_preserves_option_defaults_and_conversions(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "valid.yaml"
    path.write_text(
        'groups: []\nconfig: {aspects: [], gates: null, ranks: ["2", 3], '
        'devices: null, warmup_steps: "4", alpha: "0.1", cache_dir: null}'
    )
    groups, config = manifest.load_manifest(path)
    assert groups == ()
    assert config.aspects == ()
    assert config.gates == {}
    assert config.ranks == (2, 3)
    assert config.devices is None
    assert config.warmup_steps == 4
    assert config.alpha == 0.1
    assert config.cache_dir == tmp_path / ".cta_cache"
