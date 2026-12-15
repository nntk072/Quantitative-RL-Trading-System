# Diagram conventions

Every diagram on this site comes from one of three sources. Use the first one that fits the content, and keep each diagram's source in the repository so it can be checked.

| Source | Use it for | Checked by |
| --- | --- | --- |
| Authored Mermaid in a page | Flows, sequences, and state machines that a reader follows step by step | `tools.documentation.mermaid_lint` |
| Generated views | What the code declares: console commands, configuration sections, and contract classes | `tools.documentation.code_diagrams --check` |
| Schematic figures | Conceptual pictures that a flowchart cannot show well, such as a layered architecture or a timing rule | `tools.documentation.schematic_diagrams --check` and the figure registry |

The [visual index](../architecture/visual_index.md) lists every diagram and figure on the site with the page that shows it.

## Authored Mermaid

- Write each diagram in a plain fenced block whose language is `mermaid`. GitHub renders that form, and the site renders it too. Do not use the `{mermaid}` directive form: GitHub shows it as code, and the lint rejects it.
- Do not put a semicolon in a sequence-diagram message or note. Mermaid treats it as a statement separator and the rest of the line fails; use a comma. The lint catches this.
- Give every node a unique id. Quote labels that contain punctuation.
- The lint checks structure only: the diagram type, balanced `subgraph`/`end`, balanced brackets and quotes, and empty blocks. It does not render the diagram. Before merging a new diagram, parse it with Mermaid's own parser if Node is available. The repository does not run that parse in CI yet.

## Schematic figures

- Each schematic is a builder in `tools/documentation/schematic_diagrams.py`, listed in `PUBLISHED`. Regenerate the SVG files with `--write`. The output is byte-stable, so `--check` fails only when a builder changes.
- Register each figure in `docs/figure_registry.json` with a unique id, the page that embeds it, a description, provenance, and rights. The description is the alt text.
- Embed a figure with the MyST figure directive and give it `:alt:` text that says what the picture shows. A file name is not alt text.
- The figure validator checks both directions: every image in the docs must be registered, and every registered image must be embedded.

## Generated views

- The page [generated views](../reference/generated_views.md) is written by `tools.documentation.code_diagrams --write`. Change the generator, not the page.
- The check fails when the page no longer matches `pyproject.toml`, the top-level sections of `config/base/default.yaml`, or the contract modules it reads.

## Verification

Run the documentation gate before a change is committed. It runs the lint, the generated-view and atlas checks, the figure validator, and a Sphinx build with warnings treated as errors. A diagram that passes all of these can still fail to draw in the browser, so open the built page and look at it.
