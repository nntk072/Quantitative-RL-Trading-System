from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "scripts" / "dev" / "code_graph" / "graph_quality.py"
spec = importlib.util.spec_from_file_location("graph_quality", MODULE_PATH)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def _db() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(
        """
        create table nodes(
          name text, qualified_name text, file_path text,
          parent_name text, kind text
        );
        create table edges(
          source_qualified text, target_qualified text, file_path text,
          line integer, target_resolution text, extra text, kind text
        );
        """
    )
    return c


def test_config_path_resolves_literal_path_join_and_constant() -> None:
    tree = mod.ast.parse('ROOT / "config" / "base" / "default.yaml"', mode="eval")
    assert mod._config_path(tree.body, {}) == "config/base/default.yaml"
    literal = mod.ast.parse('"config/strategies/po3_ifvg.yaml"', mode="eval")
    assert mod._config_path(literal.body, {}) == "config/strategies/po3_ifvg.yaml"
    expr = mod.ast.parse("CONFIG", mode="eval")
    assignment = mod.ast.parse(
        'CONFIG = ROOT / "config" / "strategies" / "distribution.yaml"'
    ).body[0]
    assert isinstance(assignment, mod.ast.Assign)
    assert (
        mod._config_path(expr.body, {"CONFIG": assignment.value})
        == "config/strategies/distribution.yaml"
    )


def test_config_path_rejects_non_config_text() -> None:
    expr = mod.ast.parse('Path("README.md")', mode="eval")
    assert mod._config_path(expr.body, {}) is None


def test_graph_status_parses_legacy_text_output(monkeypatch) -> None:
    outputs = {
        (str(mod.ROOT / "tools" / "crgraph"), "status"): (
            "Nodes: 123\n"
            "Edges: 456\n"
            "Files: 78\n"
            "Languages: bash, python\n"
            "Last updated: 2026-10-20T23:37:30\n"
            "Built on branch: main\n"
            "Built at commit: deadbeef\n"
        ),
        ("git", "branch", "--show-current"): "main",
        ("git", "rev-parse", "HEAD"): "deadbeef",
    }
    monkeypatch.setattr(mod, "_run", lambda *args: outputs[args])
    status = mod.graph_status()
    assert status["nodes"] == 123
    assert status["edges"] == 456
    assert status["files"] == 78
    assert status["languages"] == ["bash", "python"]
    assert status["built_at_commit"] == "deadbeef"
    assert status["current_sha"] == "deadbeef"


def test_registry_relations_extract_literal_mapping_and_constant() -> None:
    tree = mod.ast.parse(
        'ROOT = Path(".")\n'
        'QUALITY = ROOT / "config" / "quality_experiments.yaml"\n'
        'STRATEGIES = {"distribution": ROOT / "config" / "strategies" / "distribution.yaml"}\n'
    )
    assignments = mod._module_assignments(tree)
    rels = mod._registry_relations("training/configuration/example.py", tree, assignments)
    keyed = {(r["relation_type"], r["config_path"], r["selector_or_key"]) for r in rels}
    assert ("CONFIG_CONSTANT", "config/quality_experiments.yaml", "QUALITY") in keyed
    assert ("REGISTRY_ENTRY", "config/strategies/distribution.yaml", "distribution") in keyed


def test_registry_relations_resolve_repository_root_paths() -> None:
    tree = mod.ast.parse(
        'CONFIG_DIR = repository_root(__file__) / "config"\n'
        'STRATEGIES = {"distribution": CONFIG_DIR / "strategies" / "distribution.yaml"}\n'
    )

    relations = mod._registry_relations(
        "training/configuration/strategy_overlays.py", tree, mod._module_assignments(tree)
    )

    assert any(
        relation["relation_type"] == "REGISTRY_ENTRY"
        and relation["config_path"] == "config/strategies/distribution.yaml"
        and relation["selector_or_key"] == "distribution"
        for relation in relations
    )


def test_function_default_config_path_resolves_constant() -> None:
    tree = mod.ast.parse(
        'DEFAULT = ROOT / "config" / "quality_experiments.yaml"\n'
        "def load(path=DEFAULT):\n    return path\n"
    )
    defaults = mod._function_default_config_paths(tree, mod._module_assignments(tree))
    assert defaults[("load", "path")] == "config/quality_experiments.yaml"
    wrapped = mod.ast.parse("Path(path)", mode="eval")
    assert mod._default_param_ref(wrapped.body) == "path"


def test_registry_relations_include_dynamic_selection_read() -> None:
    tree = mod.ast.parse(
        'STRATEGIES = {"distribution": ROOT / "config" / "strategies" / "distribution.yaml"}\n'
        "def select(name):\n    return STRATEGIES[name]\n"
    )
    rels = mod._registry_relations(
        "training/configuration/cli.py", tree, mod._module_assignments(tree)
    )
    selections = [r for r in rels if r["relation_type"] == "REGISTRY_SELECTION"]
    assert len(selections) == 1
    assert selections[0]["config_path"] == "config/strategies/distribution.yaml"
    assert selections[0]["selector_or_key"] == "<dynamic>"
    assert selections[0]["source_symbol"] == "select"


def test_cfg_accesses_extracts_attribute_and_subscript() -> None:
    tree = mod.ast.parse('x = cfg.env.reward_mode\ny = config["seed"]\n')
    assert mod._cfg_accesses(tree) == {"env.reward_mode", "seed"}


def test_classify_calls_distinguishes_direct_builtin_external_and_dynamic_get(monkeypatch) -> None:
    c = _db()
    src = str((mod.ROOT / "pkg" / "a.py").resolve())
    c.executemany(
        "insert into nodes values (?,?,?,?,?)",
        [
            ("only_here", f"{src}::only_here", src, "", "Function"),
            ("get", f"{src}::Store.get", src, "Store", "Function"),
        ],
    )
    c.executemany(
        "insert into edges values (?,?,?,?,?,?,?)",
        [
            (f"{src}::f", f"{src}::only_here", src, 1, "direct", "{}", "CALLS"),
            (f"{src}::f", "len", src, 2, "unresolved", "{}", "CALLS"),
            (
                f"{src}::f",
                "array",
                src,
                3,
                "unresolved",
                '{"receiver":"np","receiver_binding":"class","receiver_class":"np"}',
                "CALLS",
            ),
            (
                f"{src}::f",
                "get",
                src,
                4,
                "unresolved",
                '{"receiver":"data","receiver_binding":"unknown"}',
                "CALLS",
            ),
        ],
    )
    monkeypatch.setattr(mod, "_module_imports", lambda path: {"np": "numpy"})
    monkeypatch.setattr(mod, "_repo_top_modules", lambda: {"pkg"})
    monkeypatch.setattr(mod, "_parse_file", lambda path: ("", mod.ast.parse("")))
    audits, metrics, _ = mod.classify_calls(c)
    assert [x.category for x in audits] == [
        "internal_exact",
        "python_builtin",
        "external_library",
        "dynamic_or_indeterminate",
    ]
    assert metrics["counts"]["dynamic_or_indeterminate"] == 1


def test_imported_external_receiver_class_does_not_match_repository_method(monkeypatch) -> None:
    c = _db()
    source = str((mod.ROOT / "pkg" / "paths.py").resolve())
    candidate = str((mod.ROOT / "pkg" / "strategy_checks.py").resolve())
    c.execute(
        "insert into nodes values (?,?,?,?,?)",
        ("resolve", f"{candidate}::resolve", candidate, "", "Function"),
    )
    c.execute(
        "insert into edges values (?,?,?,?,?,?,?)",
        (
            f"{source}::resolve_config",
            "resolve",
            source,
            12,
            "unresolved",
            '{"receiver":"config_path","receiver_binding":"class","receiver_class":"Path"}',
            "CALLS",
        ),
    )
    monkeypatch.setattr(mod, "_module_imports", lambda path: {"Path": "pathlib.Path"})
    monkeypatch.setattr(mod, "_repo_top_modules", lambda: {"pkg"})
    monkeypatch.setattr(
        mod,
        "_parse_file",
        lambda path: (
            "",
            mod.ast.parse("def resolve_config(config_path):\n    config_path.resolve()\n"),
        ),
    )
    audits, _, _ = mod.classify_calls(c)
    assert audits[0].category == "external_library"
    assert audits[0].candidate_targets == []
    assert "pathlib.Path" in audits[0].resolution_reason


def test_same_module_unique_unqualified_call_becomes_exact(monkeypatch) -> None:
    c = _db()
    src = str((mod.ROOT / "pkg" / "a.py").resolve())
    c.execute(
        "insert into nodes values (?,?,?,?,?)", ("helper", f"{src}::helper", src, "", "Function")
    )
    c.execute(
        "insert into edges values (?,?,?,?,?,?,?)",
        (f"{src}::f", "helper", src, 10, "unresolved", "{}", "CALLS"),
    )
    monkeypatch.setattr(mod, "_module_imports", lambda path: {})
    monkeypatch.setattr(mod, "_repo_top_modules", lambda: {"pkg"})
    monkeypatch.setattr(
        mod, "_parse_file", lambda path: ("", mod.ast.parse("def f():\n    helper()\n"))
    )
    audits, _, _ = mod.classify_calls(c)
    assert audits[0].category == "internal_exact"
    assert "same-module" in audits[0].resolution_reason


def test_test_only_helpers_do_not_ambiguate_production_calls(monkeypatch) -> None:
    c = _db()
    source = str((mod.ROOT / "pkg" / "model.py").resolve())
    production_target = str((mod.ROOT / "pkg" / "codec.py").resolve())
    test_target = str((mod.ROOT / "tests" / "unit" / "test_model.py").resolve())
    c.executemany(
        "insert into nodes values (?,?,?,?,?)",
        [
            ("encode", f"{production_target}::encode", production_target, "", "Function"),
            ("encode", f"{test_target}::FakeCodec.encode", test_target, "FakeCodec", "Function"),
        ],
    )
    c.execute(
        "insert into edges values (?,?,?,?,?,?,?)",
        (
            f"{source}::run",
            "encode",
            source,
            2,
            "unresolved",
            '{"receiver":"codec","receiver_binding":"unknown"}',
            "CALLS",
        ),
    )
    monkeypatch.setattr(mod, "_module_imports", lambda path: {})
    monkeypatch.setattr(mod, "_repo_top_modules", lambda: {"pkg", "tests"})
    monkeypatch.setattr(
        mod,
        "_parse_file",
        lambda path: ("", mod.ast.parse("def run(codec):\n    return codec.encode()\n")),
    )

    audits, _, _ = mod.classify_calls(c)

    assert audits[0].category == "internal_unresolved"
    assert audits[0].candidate_targets == [f"{production_target}::encode"]


def test_self_method_resolves_to_enclosing_class(monkeypatch) -> None:
    c = _db()
    src = str((mod.ROOT / "pkg" / "a.py").resolve())
    other = str((mod.ROOT / "pkg" / "b.py").resolve())
    c.executemany(
        "insert into nodes values (?,?,?,?,?)",
        [
            ("step", f"{src}::A.step", src, "A", "Function"),
            ("step", f"{other}::B.step", other, "B", "Function"),
        ],
    )
    c.execute(
        "insert into edges values (?,?,?,?,?,?,?)",
        (
            f"{src}::A.run",
            "step",
            src,
            3,
            "unresolved",
            '{"receiver":"self","receiver_binding":"class","receiver_class":"A"}',
            "CALLS",
        ),
    )
    tree = mod.ast.parse("class A:\n    def run(self):\n        self.step()\n")
    monkeypatch.setattr(mod, "_module_imports", lambda path: {})
    monkeypatch.setattr(mod, "_repo_top_modules", lambda: {"pkg"})
    monkeypatch.setattr(mod, "_parse_file", lambda path: ("", tree))
    audits, _, _ = mod.classify_calls(c)
    assert audits[0].category == "internal_exact"
    assert audits[0].candidate_targets == [f"{src}::A.step"]


def test_inherited_self_method_resolves_unique_direct_base(monkeypatch) -> None:
    c = _db()
    child = str((mod.ROOT / "pkg" / "child.py").resolve())
    base = str((mod.ROOT / "pkg" / "base.py").resolve())
    c.executemany(
        "insert into nodes values (?,?,?,?,?)",
        [
            ("run", f"{base}::Base.run", base, "Base", "Function"),
            (
                "run",
                f"{mod.ROOT / 'other.py'}::Other.run",
                str(mod.ROOT / "other.py"),
                "Other",
                "Function",
            ),
        ],
    )
    c.executemany(
        "insert into edges values (?,?,?,?,?,?,?)",
        [
            (
                f"{child}::Child.call",
                "run",
                child,
                3,
                "unresolved",
                '{"receiver":"self","receiver_binding":"class","receiver_class":"Child"}',
                "CALLS",
            ),
            (f"{child}::Child", "Base", child, 1, None, "{}", "INHERITS"),
        ],
    )
    tree = mod.ast.parse("class Child(Base):\n    def call(self):\n        self.run()\n")
    monkeypatch.setattr(mod, "_module_imports", lambda path: {})
    monkeypatch.setattr(mod, "_repo_top_modules", lambda: {"pkg", "other"})
    monkeypatch.setattr(mod, "_parse_file", lambda path: ("", tree))
    monkeypatch.setattr(mod, "_reexport_map", lambda: {})
    audits, _, _ = mod.classify_calls(c)
    assert audits[0].category == "internal_exact"
    assert audits[0].candidate_targets == [f"{base}::Base.run"]
    assert "direct base class" in audits[0].resolution_reason


def test_explicit_import_unique_candidate_becomes_exact(monkeypatch) -> None:
    c = _db()
    src = str((mod.ROOT / "pkg" / "caller.py").resolve())
    target = str((mod.ROOT / "pkg" / "helpers.py").resolve())
    c.executemany(
        "insert into nodes values (?,?,?,?,?)",
        [
            ("build", f"{target}::build", target, "", "Function"),
            (
                "build",
                f"{mod.ROOT / 'other.py'}::build",
                str(mod.ROOT / "other.py"),
                "",
                "Function",
            ),
        ],
    )
    c.execute(
        "insert into edges values (?,?,?,?,?,?,?)",
        (f"{src}::run", "build", src, 2, "unresolved", "{}", "CALLS"),
    )
    monkeypatch.setattr(mod, "_module_imports", lambda path: {"build": "pkg.helpers.build"})
    monkeypatch.setattr(mod, "_repo_top_modules", lambda: {"pkg", "other"})
    monkeypatch.setattr(mod, "_parse_file", lambda path: ("", mod.ast.parse("")))
    audits, _, _ = mod.classify_calls(c)
    assert audits[0].category == "internal_exact"
    assert "explicit import" in audits[0].resolution_reason


def test_reexport_chain_is_followed_for_import_resolution(monkeypatch) -> None:
    c = _db()
    src = str((mod.ROOT / "caller.py").resolve())
    target = str((mod.ROOT / "features" / "pipeline" / "feature_matrix_builder.py").resolve())
    c.execute(
        "insert into nodes values (?,?,?,?,?)",
        ("build_features", f"{target}::build_features", target, "", "Function"),
    )
    c.execute(
        "insert into edges values (?,?,?,?,?,?,?)",
        (f"{src}::run", "build_features", src, 2, "unresolved", "{}", "CALLS"),
    )
    monkeypatch.setattr(
        mod, "_module_imports", lambda path: {"build_features": "features.build_features"}
    )
    monkeypatch.setattr(
        mod,
        "_reexport_map",
        lambda: {
            "features.build_features": "features.pipeline.build_features",
            "features.pipeline.build_features": "features.pipeline.feature_matrix_builder.build_features",
        },
    )
    monkeypatch.setattr(mod, "_repo_top_modules", lambda: {"features"})
    monkeypatch.setattr(mod, "_parse_file", lambda path: ("", mod.ast.parse("")))
    audits, _, _ = mod.classify_calls(c)
    assert audits[0].category == "internal_exact"
    assert audits[0].candidate_targets == [f"{target}::build_features"]


def test_verify_critical_fails_unresolved_required_config(monkeypatch) -> None:
    c = _db()
    monkeypatch.setattr(mod, "graph_file_set", lambda conn: {"a.py", "x.sh"})
    monkeypatch.setattr(
        mod, "tracked_files", lambda suffixes: ["a.py"] if suffixes == (".py",) else ["x.sh"]
    )
    monkeypatch.setattr(mod, "CRITICAL_SYMBOLS", ())
    monkeypatch.setattr(
        mod,
        "CRITICAL_CONFIG_POLICY",
        {"config/strategies/distribution.yaml": {"directly_traceable", "indirectly_traceable"}},
    )
    cfg = {
        "config_files": ["config/strategies/distribution.yaml"],
        "reachability": {
            "config/strategies/distribution.yaml": {
                "state": "unresolved",
                "evidence": [],
                "note": "missing",
            }
        },
    }
    result = mod.verify_critical(c, cfg)
    assert result["ok"] is False
    assert result["critical_configs"][0]["result"] is False


def test_verify_critical_allows_explicit_inactive_policy(monkeypatch) -> None:
    c = _db()
    monkeypatch.setattr(mod, "graph_file_set", lambda conn: {"a.py", "x.sh"})
    monkeypatch.setattr(
        mod, "tracked_files", lambda suffixes: ["a.py"] if suffixes == (".py",) else ["x.sh"]
    )
    monkeypatch.setattr(mod, "CRITICAL_SYMBOLS", ())
    monkeypatch.setattr(
        mod, "CRITICAL_CONFIG_POLICY", {"config/optional/disabled.yaml": {"tracked_but_inactive"}}
    )
    cfg = {
        "config_files": ["config/optional/disabled.yaml"],
        "reachability": {
            "config/optional/disabled.yaml": {
                "state": "tracked_but_inactive",
                "evidence": [],
                "note": "intentional",
            }
        },
    }
    result = mod.verify_critical(c, cfg)
    assert result["ok"] is True


def test_check_report_is_not_persisted(monkeypatch, capsys) -> None:
    observed: list[tuple[str, bool]] = []
    report = {
        "verification": {"ok": True, "critical_configs": []},
        "call_metrics": {
            "internal_resolution_rate": 1.0,
            "critical_internal_resolution_rate": 1.0,
            "counts": {"internal_exact": 1},
            "internal_call_candidates": 1,
            "critical_counts": {"internal_exact": 1},
            "critical_internal_candidates": 1,
        },
    }

    def build_report(label: str, *, persist: bool = True) -> dict[str, Any]:
        observed.append((label, persist))
        return report

    monkeypatch.setattr(mod, "build_report", build_report)
    monkeypatch.setattr(mod.sys, "argv", ["graph_quality.py", "check"])
    assert mod.main() == 0
    assert observed == [("check", False)]
    assert "Code graph quality: internal=1.0000" in capsys.readouterr().out


def test_mapping_get_lines_accept_one_or_two_positional_args() -> None:
    tree = mod.ast.parse("a.get('k')\nb.get(k)\nc.get('k', 1)\nd.get('k', 1, 2)\n")
    assert mod._mapping_get_lines(tree) == {1, 2, 3}


def test_untyped_dict_get_with_string_key_is_builtin_mapping_call(monkeypatch) -> None:
    c = _db()
    src = str((mod.ROOT / "pkg" / "a.py").resolve())
    c.executemany(
        "insert into nodes values (?,?,?,?,?)",
        [
            ("get", f"{src}::Store.get", src, "Store", "Function"),
            ("get", f"{src}::Other.get", src, "Other", "Function"),
        ],
    )
    c.executemany(
        "insert into edges values (?,?,?,?,?,?,?)",
        [
            (f"{src}::f", "get", src, 2, "unresolved", '{"receiver":"data"}', "CALLS"),
        ],
    )
    snippet = "def f(data):\n    return data.get('k')\n"
    monkeypatch.setattr(mod, "_module_imports", lambda path: {})
    monkeypatch.setattr(mod, "_repo_top_modules", lambda: {"pkg"})
    monkeypatch.setattr(mod, "_parse_file", lambda path: (snippet, mod.ast.parse(snippet)))
    audits, metrics, _ = mod.classify_calls(c)
    assert [x.category for x in audits] == ["python_builtin"]
    assert metrics["counts"].get("internal_ambiguous", 0) == 0


def _single_edge_db(
    target: str, receiver: str, extra: str, candidates: list[tuple[str, str, str, str]]
) -> Any:
    c = _db()
    src = str((mod.ROOT / "pkg" / "a.py").resolve())
    c.executemany(
        "insert into nodes values (?,?,?,?,?)",
        [
            (name, f"{path}::{qual}", path, parent, "Function")
            for name, path, qual, parent in candidates
        ],
    )
    c.execute(
        "insert into edges values (?,?,?,?,?,?,?)",
        (f"{src}::f", target, src, 2, "unresolved", extra, "CALLS"),
    )
    return c


def test_unbound_builtin_name_with_repo_method_is_builtin(monkeypatch) -> None:
    other = str((mod.ROOT / "pkg" / "b.py").resolve())
    c = _single_edge_db("next", "", "{}", [("next", other, "Store.next", "Store")])
    snippet = "def f(it):\n    return next(it)\n"
    monkeypatch.setattr(mod, "_module_imports", lambda path: {})
    monkeypatch.setattr(mod, "_repo_top_modules", lambda: {"pkg"})
    monkeypatch.setattr(mod, "_parse_file", lambda path: (snippet, mod.ast.parse(snippet)))
    audits, _, _ = mod.classify_calls(c)
    assert audits[0].category == "python_builtin"


def test_module_level_next_definition_keeps_name_repository_owned(monkeypatch) -> None:
    here = str((mod.ROOT / "pkg" / "a.py").resolve())
    c = _single_edge_db("next", "", "{}", [("next", here, "next", "")])
    snippet = "def next(it):\n    return it\n\ndef f(it):\n    return next(it)\n"
    monkeypatch.setattr(mod, "_module_imports", lambda path: {})
    monkeypatch.setattr(mod, "_repo_top_modules", lambda: {"pkg"})
    monkeypatch.setattr(mod, "_parse_file", lambda path: (snippet, mod.ast.parse(snippet)))
    audits, _, _ = mod.classify_calls(c)
    assert audits[0].category != "python_builtin"


def test_untyped_stdlib_method_with_only_module_level_candidates_is_external(monkeypatch) -> None:
    other = str((mod.ROOT / "pkg" / "b.py").resolve())
    c = _single_edge_db(
        "read_text", "", '{"receiver":"path"}', [("read_text", other, "read_text", "")]
    )
    snippet = "def f(path):\n    return path.read_text()\n"
    monkeypatch.setattr(mod, "_module_imports", lambda path: {})
    monkeypatch.setattr(mod, "_repo_top_modules", lambda: {"pkg"})
    monkeypatch.setattr(mod, "_parse_file", lambda path: (snippet, mod.ast.parse(snippet)))
    audits, _, _ = mod.classify_calls(c)
    assert audits[0].category == "external_library"


def test_untyped_read_text_with_repo_class_method_is_name_rule_indeterminate(monkeypatch) -> None:
    other = str((mod.ROOT / "pkg" / "b.py").resolve())
    third = str((mod.ROOT / "pkg" / "c.py").resolve())
    c = _single_edge_db(
        "read_text",
        "",
        '{"receiver":"path"}',
        [("read_text", other, "Store.read_text", "Store"), ("read_text", third, "read_text", "")],
    )
    snippet = "def f(path):\n    return path.read_text()\n"
    monkeypatch.setattr(mod, "_module_imports", lambda path: {})
    monkeypatch.setattr(mod, "_repo_top_modules", lambda: {"pkg"})
    monkeypatch.setattr(mod, "_parse_file", lambda path: (snippet, mod.ast.parse(snippet)))
    audits, _, _ = mod.classify_calls(c)
    assert audits[0].category == "dynamic_or_indeterminate"


def test_untyped_approved_repo_method_name_is_indeterminate(monkeypatch) -> None:
    other = str((mod.ROOT / "pkg" / "b.py").resolve())
    third = str((mod.ROOT / "pkg" / "c.py").resolve())
    c = _single_edge_db(
        "reset",
        "",
        '{"receiver":"env"}',
        [("reset", other, "Env.reset", "Env"), ("reset", third, "Cache.reset", "Cache")],
    )
    snippet = "def f(env):\n    return env.reset()\n"
    monkeypatch.setattr(mod, "_module_imports", lambda path: {})
    monkeypatch.setattr(mod, "_repo_top_modules", lambda: {"pkg"})
    monkeypatch.setattr(mod, "_parse_file", lambda path: (snippet, mod.ast.parse(snippet)))
    audits, _, _ = mod.classify_calls(c)
    assert audits[0].category == "dynamic_or_indeterminate"
