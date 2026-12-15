# Write and maintain module pages

Use this guide when you add or change a package page in
[`docs/reference/packages/`](../reference/packages/README.md). The pages follow two published
standards:

- [Diátaxis](https://diataxis.fr/): a module page is explanation plus reference
  for one package. Keep task steps in the [how-to guides](README.md) and exact
  settings in the [configuration reference](../reference/configuration.md).
- [Google developer documentation style guide](https://developers.google.com/style):
  describe every public item, keep examples short, and link each API name to its
  reference.

## Required sections

Every package page has these level-two headings, in this order. Module-specific
sections, such as *Run lifecycle*, may appear between *Inputs and outputs* and
*Public API*. *Diagrams* is optional and follows *Limitations*.

| Section | What it says |
|---|---|
| Purpose | What the package decides and what it explicitly does not decide. |
| Inputs and outputs | A table of what the package receives and produces. |
| Public API | A link to the generated public API reference and any console command. |
| Configuration | The `config/base/default.yaml` sections the package owns or shares. |
| Invariants | The repository rules that bind the package, each cited to `AGENTS.md` or a named config comment. |
| Failure modes | The exception types the package raises, most common first. |
| Tests | Where the unit tests live and the command that runs them. |
| Limitations | The boundaries of what the package guarantees. Not to-do items. |
| Implementation reference | The source paths that implement the package. |

[`README.md`](../reference/packages/README.md) and `repository_layout.md` are not package
pages and are exempt.

## What is enforced

- `module_page_gaps()` in `tools/documentation/check_docs.py` fails when a
  required heading is missing or out of order. The architecture test
  `test_every_package_module_page_has_the_standard_sections` runs it.
- The same checker verifies every local link and every backticked source path,
  so a renamed file breaks the documentation check.

## Writing rules

- Configuration ownership follows the owner column of the
  [configuration reference](../reference/configuration.md). A section shared by
  two packages is listed under both.
- Do not write counts of symbols, tests, or exceptions in prose. They drift.
  The generated reference and the test folder are the sources.
- Use repository-relative paths. Do not use machine-specific absolute paths.
- Write limitations as boundaries, for example "does not validate broker fills",
  not as to-do items.
- Cite each invariant to the rule it comes from. If no rule binds a package, say
  so rather than inventing one.

## Known gaps

- *Failure modes* lists exception types. It does not yet describe each failure's
  cause, the caller's handling, or the recovery path.
- *Configuration* records ownership by section, not which keys each function
  reads. Confirm reads in the source before relying on them.
- *Invariants* cites `AGENTS.md`. The pages do not yet link to the tests that
  enforce each rule.

## Adding a package page

1. Create `docs/reference/packages/<package>.md` with the required sections, in order.
2. Add a row for it to [`docs/reference/packages/README.md`](../reference/packages/README.md).
3. Run `python -m tools.documentation.check_docs`, then
   `python -m tools.documentation.inventory --write`.
4. Run `python -m pytest tests/architecture/test_documentation_contracts.py -q`.
