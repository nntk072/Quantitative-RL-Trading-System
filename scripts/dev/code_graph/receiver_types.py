"""Conservative receiver-type inference for code-graph call audits.

The resolver reads only repository sources and infers a receiver class from
parameter annotations, local constructor calls, class attributes and annotated
return types. A receiver is reported only when every visible binding agrees.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

_MAX_DEPTH = 8
_MAX_MRO = 8
_LATE = 10**9
_FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_BUILTIN_CLASSES = frozenset(
    {"bool", "bytes", "complex", "dict", "float", "frozenset", "int", "list", "set", "str", "tuple"}
)
_NON_CLASS_ANNOTATIONS = frozenset({"Any", "object", "Self"})
_Owner = ast.Module | ast.FunctionDef | ast.AsyncFunctionDef
_Parsed = tuple[ast.Module, dict[ast.AST, ast.AST]]


@dataclass(frozen=True)
class ClassRef:
    """Class identity: a repository class (file and name) or an external type (root and name)."""

    file_path: str
    name: str
    external_root: str = ""

    @property
    def is_external(self) -> bool:
        """Whether the class is defined outside the repository."""
        return bool(self.external_root)


@dataclass(frozen=True)
class Typed:
    """An inferred value type: an instance of ``cref`` or the class object itself."""

    cref: ClassRef
    class_object: bool


@dataclass(frozen=True)
class CallReceiver:
    """Inferred receiver of one attribute call, with an evidence string."""

    typed: Typed
    evidence: str


@dataclass(frozen=True)
class _Scope:
    file_path: str
    funcs: tuple[ast.AST, ...]
    line: int


@dataclass(frozen=True)
class _Entry:
    """One binding of a name, evaluated in the scope where it was written."""

    scope: _Scope
    lineno: int
    annotation: ast.expr | None = None
    value: ast.expr | None = None
    direct: Typed | None = None


class ReceiverTypeResolver:
    """Infers receiver classes for attribute calls from annotations and local bindings."""

    def __init__(
        self,
        root: Path,
        imports_for: Callable[[str], dict[str, str]],
        repo_roots: frozenset[str],
        reexport: Callable[[str], str],
    ) -> None:
        """Create a resolver over the repository rooted at ``root``.

        Args:
            root: Repository root used to read source files.
            imports_for: Returns the import-name map for a repository-relative file.
            repo_roots: Top-level module names owned by the repository.
            reexport: Maps a dotted import target through re-export chains.
        """
        self._root = root
        self._imports_for = imports_for
        self._repo_roots = repo_roots
        self._reexport = reexport
        self._parsed_cache: dict[str, _Parsed | None] = {}
        self._call_cache: dict[str, dict[tuple[int, str], ast.Call | None]] = {}
        self._table_cache: dict[tuple[str, int], dict[str, list[_Entry]]] = {}
        self._top_cache: dict[str, dict[str, ast.AST]] = {}
        self._attr_cache: dict[tuple[str, str, str], Typed | None] = {}
        self._active: set[tuple[str, str, str]] = set()

    def resolve_call(self, file_path: str, line: int, attr: str) -> CallReceiver | None:
        """Infer the receiver of the single ``<receiver>.<attr>(...)`` call on ``line``.

        Args:
            file_path: Repository-relative path of the calling file.
            line: Source line of the call.
            attr: Attribute name being called.

        Returns:
            The inferred receiver, or None when the call is absent, duplicated, or untyped.
        """
        parsed = self._parsed(file_path)
        if parsed is None:
            return None
        call = self._call_index(file_path).get((line, attr))
        if call is None or not isinstance(call.func, ast.Attribute):
            return None
        scope = _Scope(file_path, _function_chain(call, parsed[1]), line)
        typed = self._type_of(call.func.value, scope, 0)
        if typed is None:
            return None
        return CallReceiver(typed, f"receiver type inferred from {_describe(typed)}")

    def resolve_plain_call(self, file_path: str, line: int, name: str) -> str | None:
        """Return the file defining the top-level function called as ``name(...)`` on ``line``.

        Args:
            file_path: Repository-relative path of the calling file.
            line: Source line of the call.
            name: Plain function name being called.

        Returns:
            Repository-relative path of the defining file, or None when the name is
            shadowed locally, not a top-level function, or not statically visible.
        """
        parsed = self._parsed(file_path)
        if parsed is None:
            return None
        call = self._call_index(file_path).get((line, name))
        if call is None or not isinstance(call.func, ast.Name):
            return None
        chain = _function_chain(call, parsed[1])
        for func in chain:
            if isinstance(func, _FUNCTION_NODES) and name in self._table(
                file_path, func, parsed[1]
            ):
                return None
        found = self._function_node(name, file_path)
        return None if found is None else found[1]

    def mro(self, cref: ClassRef) -> list[ClassRef]:
        """Return the class followed by its repository base classes, breadth first.

        Args:
            cref: Repository class to expand.

        Returns:
            Distinct repository classes in lookup order, capped at a small fixed size.
        """
        ordered: list[ClassRef] = []
        queue: list[ClassRef] = [cref]
        while queue and len(ordered) < _MAX_MRO:
            current = queue.pop(0)
            if current in ordered:
                continue
            ordered.append(current)
            node = self._class_node(current)
            if node is None:
                continue
            for base in node.bases:
                typed = self._annotation(base, current.file_path, 0)
                if typed is not None and not typed.cref.is_external:
                    queue.append(typed.cref)
        return ordered

    def _parsed(self, file_path: str) -> _Parsed | None:
        if file_path not in self._parsed_cache:
            parsed: _Parsed | None = None
            try:
                tree = ast.parse((self._root / file_path).read_text(encoding="utf-8"))
                parents = {
                    child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
                }
                parsed = (tree, parents)
            except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
                parsed = None
            self._parsed_cache[file_path] = parsed
        return self._parsed_cache[file_path]

    def _call_index(self, file_path: str) -> dict[tuple[int, str], ast.Call | None]:
        if file_path not in self._call_cache:
            index: dict[tuple[int, str], ast.Call | None] = {}
            parsed = self._parsed(file_path)
            nodes: list[ast.AST] = list(ast.walk(parsed[0])) if parsed else []
            for node in nodes:
                if not isinstance(node, ast.Call):
                    continue
                if isinstance(node.func, ast.Attribute):
                    key = (node.lineno, node.func.attr)
                elif isinstance(node.func, ast.Name):
                    key = (node.lineno, node.func.id)
                else:
                    continue
                index[key] = None if key in index else node
            self._call_cache[file_path] = index
        return self._call_cache[file_path]

    def _top_level(self, file_path: str) -> dict[str, ast.AST]:
        if file_path not in self._top_cache:
            defs: dict[str, ast.AST] = {}
            parsed = self._parsed(file_path)
            for node in parsed[0].body if parsed else []:
                if isinstance(node, (ast.ClassDef, *_FUNCTION_NODES)):
                    defs[node.name] = node
            self._top_cache[file_path] = defs
        return self._top_cache[file_path]

    def _table(
        self, file_path: str, owner: _Owner, parents: dict[ast.AST, ast.AST]
    ) -> dict[str, list[_Entry]]:
        key = (file_path, id(owner))
        if key not in self._table_cache:
            chain = _function_chain(owner, parents)
            table: dict[str, list[_Entry]] = {}
            if isinstance(owner, _FUNCTION_NODES):
                _add_parameters(table, owner, file_path, parents, chain)
            in_function = isinstance(owner, _FUNCTION_NODES)
            for node in _own_nodes(owner):
                _record_binding(node, table, file_path, chain, in_function)
            self._table_cache[key] = table
        return self._table_cache[key]

    def _type_of(self, expr: ast.expr, scope: _Scope, depth: int) -> Typed | None:
        if depth > _MAX_DEPTH:
            return None
        if isinstance(expr, ast.Name):
            return self._name_type(expr.id, scope, depth)
        if isinstance(expr, ast.Call):
            return self._call_type(expr, scope, depth)
        if isinstance(expr, ast.Attribute):
            base = self._type_of(expr.value, scope, depth + 1)
            if base is None or base.class_object or base.cref.is_external:
                return None
            return self._class_attribute(base.cref, expr.attr, depth + 1)
        return None

    def _name_type(self, name: str, scope: _Scope, depth: int) -> Typed | None:
        parsed = self._parsed(scope.file_path)
        if parsed is None:
            return None
        for func in reversed(scope.funcs):
            if not isinstance(func, _FUNCTION_NODES):
                continue
            table = self._table(scope.file_path, func, parsed[1])
            if name in table:
                return self._agree(table[name], scope.line, depth)
        return self._module_name(name, scope.file_path, depth)

    def _module_name(self, name: str, file_path: str, depth: int) -> Typed | None:
        parsed = self._parsed(file_path)
        if parsed is None:
            return None
        table = self._table(file_path, parsed[0], parsed[1])
        if name in table:
            return self._agree(table[name], _LATE, depth)
        imports = self._imports_for(file_path)
        if name in imports:
            return self._class_from_dotted(self._reexport(imports[name]))
        return None

    def _is_repo_root(self, root: str) -> bool:
        return (
            root in self._repo_roots
            or (self._root / root).is_dir()
            or (self._root / f"{root}.py").is_file()
        )

    def _class_from_dotted(self, dotted: str) -> Typed | None:
        module, _, name = dotted.rpartition(".")
        root = dotted.split(".", 1)[0]
        if not self._is_repo_root(root):
            return Typed(ClassRef("", name, root), class_object=True)
        if not module:
            return None
        for candidate in _module_files(module):
            if (self._root / candidate).is_file():
                node = self._top_level(candidate).get(name)
                if isinstance(node, ast.ClassDef):
                    return Typed(ClassRef(candidate, name), class_object=True)
                return None
        return None

    def _agree(self, entries: list[_Entry], line: int, depth: int) -> Typed | None:
        relevant = [entry for entry in entries if entry.lineno < line]
        if not relevant:
            return None
        results = [self._entry_type(entry, depth) for entry in relevant]
        first = results[0]
        if first is None or any(item != first for item in results[1:]):
            return None
        return first

    def _entry_type(self, entry: _Entry, depth: int) -> Typed | None:
        if entry.direct is not None:
            return entry.direct
        if entry.annotation is not None:
            return self._annotation(entry.annotation, entry.scope.file_path, depth + 1)
        if entry.value is not None:
            return self._type_of(entry.value, replace(entry.scope, line=entry.lineno), depth + 1)
        return None

    def _call_type(self, call: ast.Call, scope: _Scope, depth: int) -> Typed | None:
        if isinstance(call.func, (ast.Name, ast.Attribute)):
            target = self._type_of(call.func, scope, depth + 1)
            if target is not None and target.class_object:
                return Typed(target.cref, class_object=False)
        return self._return_type(call.func, scope, depth + 1)

    def _return_type(self, func: ast.expr, scope: _Scope, depth: int) -> Typed | None:
        if isinstance(func, ast.Name):
            found = self._function_node(func.id, scope.file_path)
        elif isinstance(func, ast.Attribute):
            base = self._type_of(func.value, scope, depth + 1)
            if base is None or base.class_object or base.cref.is_external:
                return None
            found = self._method_node(base.cref, func.attr)
        else:
            return None
        if found is None:
            return None
        return self._function_return(found[0], found[1], depth + 1)

    def _function_return(self, node: ast.AST, file_path: str, depth: int) -> Typed | None:
        if not isinstance(node, _FUNCTION_NODES):
            return None
        if node.returns is not None:
            return self._annotation(node.returns, file_path, depth + 1)
        parsed = self._parsed(file_path)
        if parsed is None:
            return None
        chain = _function_chain(node, parsed[1])
        entries = [
            _Entry(_Scope(file_path, chain, sub.lineno), sub.lineno, value=sub.value)
            for sub in _own_nodes(node)
            if isinstance(sub, ast.Return) and sub.value is not None and not _is_none(sub.value)
        ]
        return self._agree(entries, _LATE, depth + 1) if entries else None

    def _function_node(self, name: str, file_path: str) -> tuple[ast.AST, str] | None:
        node = self._top_level(file_path).get(name)
        if isinstance(node, _FUNCTION_NODES):
            return node, file_path
        imports = self._imports_for(file_path)
        if name not in imports:
            return None
        module, _, leaf = self._reexport(imports[name]).rpartition(".")
        if not module or not self._is_repo_root(module.split(".", 1)[0]):
            return None
        for candidate in _module_files(module):
            if (self._root / candidate).is_file():
                target = self._top_level(candidate).get(leaf)
                return (target, candidate) if isinstance(target, _FUNCTION_NODES) else None
        return None

    def _method_node(self, cref: ClassRef, attr: str) -> tuple[ast.AST, str] | None:
        for owner in self.mro(cref):
            node = self._class_node(owner)
            if node is None:
                continue
            for stmt in node.body:
                if isinstance(stmt, _FUNCTION_NODES) and stmt.name == attr:
                    return stmt, owner.file_path
        return None

    def _class_node(self, cref: ClassRef) -> ast.ClassDef | None:
        if cref.is_external:
            return None
        node = self._top_level(cref.file_path).get(cref.name)
        if isinstance(node, ast.ClassDef):
            return node
        parsed = self._parsed(cref.file_path)
        if parsed is None:
            return None
        for candidate in ast.walk(parsed[0]):
            if isinstance(candidate, ast.ClassDef) and candidate.name == cref.name:
                return candidate
        return None

    def _class_attribute(self, cref: ClassRef, attr: str, depth: int) -> Typed | None:
        key = (cref.file_path, cref.name, attr)
        if key in self._attr_cache:
            return self._attr_cache[key]
        if depth > _MAX_DEPTH or key in self._active:
            return None
        node = self._class_node(cref)
        if node is None:
            return None
        self._active.add(key)
        try:
            entries = self._attribute_entries(cref, node, attr)
            result = self._agree(entries, _LATE, depth) if entries else None
        finally:
            self._active.discard(key)
        self._attr_cache[key] = result
        return result

    def _attribute_entries(self, cref: ClassRef, node: ast.ClassDef, attr: str) -> list[_Entry]:
        parsed = self._parsed(cref.file_path)
        if parsed is None:
            return []
        entries: list[_Entry] = []
        for stmt in node.body:
            if (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == attr
            ):
                scope = _Scope(cref.file_path, (), stmt.lineno)
                entries.append(
                    _Entry(scope, stmt.lineno, annotation=stmt.annotation, value=stmt.value)
                )
            elif isinstance(stmt, _FUNCTION_NODES):
                chain = _function_chain(stmt, parsed[1])
                for sub in _own_nodes(stmt):
                    entries.extend(_self_assignments(sub, attr, cref.file_path, chain))
        return entries

    def _annotation(self, node: ast.expr, file_path: str, depth: int) -> Typed | None:
        if depth > _MAX_DEPTH:
            return None
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, str):
                return None
            try:
                parsed_expr = ast.parse(node.value, mode="eval").body
            except SyntaxError:
                return None
            return self._annotation(parsed_expr, file_path, depth + 1)
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = _dotted(node)
            if name is None or name in _NON_CLASS_ANNOTATIONS:
                return None
            return _instance(self._dotted_class(name, file_path, depth + 1))
        if isinstance(node, ast.Subscript):
            base = _dotted(node.value)
            if base is None:
                return None
            tail = base.rsplit(".", 1)[-1]
            if tail == "Optional":
                return self._annotation(node.slice, file_path, depth + 1)
            if tail == "Union":
                elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
                non_none = [elt for elt in elts if not _is_none(elt)]
                if len(non_none) == 1:
                    return self._annotation(non_none[0], file_path, depth + 1)
                return None
            return _instance(self._dotted_class(base, file_path, depth + 1))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            non_none = [side for side in (node.left, node.right) if not _is_none(side)]
            if len(non_none) == 1:
                return self._annotation(non_none[0], file_path, depth + 1)
        return None

    def _dotted_class(self, name: str, file_path: str, depth: int) -> Typed | None:
        if depth > _MAX_DEPTH:
            return None
        head, dot, rest = name.partition(".")
        if not dot:
            typed = self._module_name(head, file_path, depth + 1)
            if typed is not None:
                return typed if typed.class_object else None
            if head in _BUILTIN_CLASSES:
                return Typed(ClassRef("", head, "builtins"), class_object=True)
            return None
        imports = self._imports_for(file_path)
        if head not in imports:
            return None
        return self._class_from_dotted(f"{self._reexport(imports[head])}.{rest}")


def _instance(typed: Typed | None) -> Typed | None:
    return None if typed is None else Typed(typed.cref, class_object=False)


def _describe(typed: Typed) -> str:
    origin = typed.cref.external_root or typed.cref.file_path
    kind = "class object" if typed.class_object else "instance"
    return f"{kind} {origin}:{typed.cref.name}"


def _module_files(module: str) -> tuple[str, str]:
    path = module.replace(".", "/")
    return f"{path}.py", f"{path}/__init__.py"


def _dotted(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _is_none(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _function_chain(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> tuple[ast.AST, ...]:
    chain: list[ast.AST] = []
    current: ast.AST | None = node
    while current is not None:
        if isinstance(current, _FUNCTION_NODES):
            chain.append(current)
        current = parents.get(current)
    return tuple(reversed(chain))


def _own_nodes(owner: _Owner) -> Iterator[ast.AST]:
    stack: list[ast.AST] = list(owner.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPE_NODES):
            stack.extend(ast.iter_child_nodes(node))


def _put(table: dict[str, list[_Entry]], name: str, entry: _Entry) -> None:
    table.setdefault(name, []).append(entry)


def _is_staticmethod(func: ast.AST) -> bool:
    return isinstance(func, _FUNCTION_NODES) and any(
        isinstance(dec, ast.Name) and dec.id == "staticmethod" for dec in func.decorator_list
    )


def _add_parameters(
    table: dict[str, list[_Entry]],
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    file_path: str,
    parents: dict[ast.AST, ast.AST],
    chain: tuple[ast.AST, ...],
) -> None:
    scope = _Scope(file_path, chain, func.lineno)
    args = func.args
    owner_node = parents.get(func)
    for index, arg in enumerate([*args.posonlyargs, *args.args]):
        direct = None
        if index == 0 and isinstance(owner_node, ast.ClassDef) and not _is_staticmethod(func):
            direct = Typed(ClassRef(file_path, owner_node.name), class_object=arg.arg == "cls")
        _put(table, arg.arg, _Entry(scope, func.lineno, annotation=arg.annotation, direct=direct))
    for arg in args.kwonlyargs:
        _put(table, arg.arg, _Entry(scope, func.lineno, annotation=arg.annotation))
    for star in (args.vararg, args.kwarg):
        if star is not None:
            # Starred parameters hold containers, so their annotation is not the value type.
            _put(table, star.arg, _Entry(scope, func.lineno))


def _record_binding(
    node: ast.AST,
    table: dict[str, list[_Entry]],
    file_path: str,
    chain: tuple[ast.AST, ...],
    in_function: bool,
) -> None:
    lineno = getattr(node, "lineno", 0)
    scope = _Scope(file_path, chain, lineno)
    if isinstance(node, ast.Assign):
        for target in node.targets:
            _bind_names(target, lineno, node.value, None, table, scope)
    elif isinstance(node, ast.AnnAssign):
        _bind_names(node.target, lineno, node.value, node.annotation, table, scope)
    elif isinstance(node, ast.NamedExpr):
        _bind_names(node.target, lineno, node.value, None, table, scope)
    elif isinstance(node, (ast.AugAssign, ast.For, ast.AsyncFor)):
        _bind_names(node.target, lineno, None, None, table, scope)
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        for item in node.items:
            if item.optional_vars is not None:
                _bind_names(item.optional_vars, lineno, None, None, table, scope)
    elif isinstance(node, ast.ExceptHandler) and node.name:
        _put(table, node.name, _Entry(scope, lineno))
    elif isinstance(node, ast.ClassDef):
        direct = Typed(ClassRef(file_path, node.name), class_object=True)
        _put(table, node.name, _Entry(scope, lineno, direct=direct))
    elif isinstance(node, _FUNCTION_NODES):
        _put(table, node.name, _Entry(scope, lineno))
    elif in_function and isinstance(node, (ast.Import, ast.ImportFrom)):
        for alias in node.names:
            _put(table, alias.asname or alias.name.split(".")[0], _Entry(scope, lineno))


def _bind_names(
    target: ast.AST,
    lineno: int,
    value: ast.expr | None,
    annotation: ast.expr | None,
    table: dict[str, list[_Entry]],
    scope: _Scope,
) -> None:
    if isinstance(target, ast.Name):
        _put(table, target.id, _Entry(scope, lineno, annotation=annotation, value=value))
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _bind_names(elt, lineno, None, None, table, scope)
    elif isinstance(target, ast.Starred):
        _bind_names(target.value, lineno, None, None, table, scope)


def _self_assignments(
    node: ast.AST, attr: str, file_path: str, chain: tuple[ast.AST, ...]
) -> list[_Entry]:
    if isinstance(node, ast.Assign):
        targets: list[ast.expr] = list(node.targets)
        annotation: ast.expr | None = None
        value: ast.expr | None = node.value
    elif isinstance(node, ast.AnnAssign):
        targets, annotation, value = [node.target], node.annotation, node.value
    else:
        return []
    scope = _Scope(file_path, chain, node.lineno)
    found: list[_Entry] = []
    for target in targets:
        members = target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]
        for member in members:
            if _is_self_attr(member, attr):
                # Tuple-unpacked or otherwise untyped writes stay unknown, so they block agreement.
                typed_value = value if member is target else None
                typed_note = annotation if member is target else None
                found.append(_Entry(scope, node.lineno, annotation=typed_note, value=typed_value))
    return found


def _is_self_attr(node: ast.AST, attr: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and node.attr == attr
    )
