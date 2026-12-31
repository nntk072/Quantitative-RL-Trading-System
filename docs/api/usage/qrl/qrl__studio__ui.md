# QRL Studio & CLI · `studio.ui`

This page contains 1 public callable records owned by `qrl.studio.ui`. Status reflects the exported contract, not a promise that all internal behavior is stable.

## `render_studio_html`

**Kind:** function · **Status:** stable · **Owner:** `qrl.studio.ui`

**Purpose:** Return the self-contained single-page HTML for QRL Studio v2.

**Exact API:** {py:obj}`qrl.studio.ui.render_studio_html` · **Source:** [qrl/studio/ui.py:971](../../../../qrl/studio/ui.py#L971)

**Inputs and outputs:**

- **Returns:**

  ```text
  UTF-8 HTML document with zero external CDN dependencies.
  ```

**Observed usage:**

1. [test fixture: `test_studio_html_has_no_unreplaced_placeholders`](../../../../tests/unit/qrl/test_studio_ui_integrity.py#L45)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_studio_html_has_no_unreplaced_placeholders() -> None:
    html = render_studio_html()
    for token in ("__CSS__", "__CHART_PANEL__", "__CHART_JS__"):
        assert token not in html
    assert not re.search(r'onclick="[^"]*\(\'\'', html), (
        "Found Python-unescaped single quote inside JS onclick handler"
    )
```

2. [test fixture: `test_studio_onclick_handlers_are_defined`](../../../../tests/unit/qrl/test_studio_ui_integrity.py#L55)

Source excerpt (not standalone); follow the linked caller for imports and setup.

```python
def test_studio_onclick_handlers_are_defined() -> None:
    html = render_studio_html()
    script = _extract_script(html)
    defined = set(re.findall(r"(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", script))
    calls = re.findall(r'onclick="([A-Za-z_][A-Za-z0-9_]*)\s*\(', html)
    missing = sorted({fn for fn in calls if fn != "if" and fn not in defined})
    assert missing == [], f"Undefined onclick handlers: {missing}"
```

These excerpts demonstrate the API with the named project fixtures; adapt their setup to the documented contract before reusing them.

**Workflow context:**

- Semantic domain guide: {doc}`../../domains/engineering`
- Generated package reference: {doc}`../../generated/qrl/index`
