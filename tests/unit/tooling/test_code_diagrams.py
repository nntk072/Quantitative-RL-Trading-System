"""Contracts for the diagrams generated from the repository's own declarations."""

from __future__ import annotations

from pathlib import Path

from tools.documentation import code_diagrams as views
from tools.documentation.deployment_reference import console_scripts


def test_command_surface_links_each_command_to_its_target(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "x"\n\n[project.scripts]\n'
        'qrl-data = "market_data.cli:main"\nqrl-train = "training.cli:main"\n',
        encoding="utf-8",
    )
    text = views.command_surface(pyproject, tmp_path)
    assert text.startswith("flowchart LR")
    assert 'cmd_qrl_data["qrl-data"]' in text
    assert "cmd_qrl_data --> target_market_data_cli_main" in text
    assert "cmd_qrl_train --> target_training_cli_main" in text


def test_repository_command_surface_covers_every_console_script() -> None:
    text = views.command_surface(views.ROOT / "pyproject.toml")
    for command in console_scripts(views.ROOT / "pyproject.toml"):
        assert f'["{command}"]' in text


def test_configuration_mindmap_counts_leaf_keys_per_section(tmp_path: Path) -> None:
    config = tmp_path / "default.yaml"
    config.write_text(
        "session:\n  start: 1\n  end: 2\nflag: true\nlist_section: [1, 2, 3]\n",
        encoding="utf-8",
    )
    text = views.configuration_mindmap(config)
    assert text.startswith("mindmap")
    assert "session, 2 keys" in text
    assert "flag, 1 key" in text
    assert "list_section, 3 keys" in text


def test_contract_classes_read_dataclass_fields_and_skip_class_variables(tmp_path: Path) -> None:
    module = tmp_path / "contracts.py"
    module.write_text(
        "from dataclasses import dataclass\nfrom typing import ClassVar\n\n"
        "@dataclass(frozen=True)\nclass Pair:\n    left: int\n    right: str | None\n"
        "    KIND: ClassVar[str] = 'pair'\n\n"
        "class Plain:\n    x: int = 1\n",
        encoding="utf-8",
    )
    classes = views.contract_classes([module], tmp_path)
    assert [contract.name for contract in classes] == ["Pair"]
    assert classes[0].fields == (("left", "int"), ("right", "str | None"))


def test_contract_diagram_links_a_field_to_the_contract_it_holds() -> None:
    classes = [
        views.ContractClass("Inner", "m.py", (("value", "float"),)),
        views.ContractClass("Outer", "m.py", (("inner", "Inner"), ("labels", "tuple[str, ...]"))),
    ]
    text = views.contract_class_diagram(classes)
    assert "Outer --> Inner : inner" in text
    assert "+tuple~str, ...~ labels" in text
