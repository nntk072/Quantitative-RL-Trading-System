import { studioText, type StudioMessage } from "../i18n";
import React, { useEffect, useRef, useState } from "react";
import { apiGet, apiPost } from "../api";

type Ref = { kind: string; id: string; sha256?: string; scope?: string; size_bytes?: number; as_of?: string; matches?: { name: string; line: number }[] };
type Thread = { id: string; name: string; mode: string; pinned: boolean; turns: any[] };
type Props = { account: string; workspace: string; onClose: () => void };
const endpoint = "/api/assistant";
const uid = () => crypto.randomUUID().replace(/-/g, "");
function scoped(account: string) {
  const headers = { "X-Studio-Workspace": account };
  return {
    get: <T,>(url: string) => apiGet<T>(url, headers),
    post: (body: any) => apiPost<any>(endpoint, body, headers, body.action === "draft_save"),
  };
}
const pretty = (value: unknown) => JSON.stringify(value, null, 2);
const canonical = (value: unknown) => JSON.stringify(value, (_, item) =>
  item && typeof item === "object" && !Array.isArray(item)
    ? Object.fromEntries(Object.keys(item).sort().map(key => [key, item[key]])) : item);
const pendingDrafts = new Set<string>();

export function confirmLeaveDrafts() {
  if (!pendingDrafts.size) return true;
  if (!window.confirm(studioText("A workspace draft is still saving or has a conflict. Leave and discard unsaved changes?"))) return false;
  pendingDrafts.clear();
  return true;
}

function useWorkspaceDraft(account: string, kind: "editor" | "notebook", value: any, restore: (v: any) => void) {
  const { get, post } = scoped(account);
  const key = account + ":" + kind;
  const [ready, setReady] = useState(false);
  const [error, setError] = useState("");
  const state = useRef({ revision: null as string | null, saved: "", desired: "", running: false, blocked: false });
  const restoreRef = useRef(restore);
  restoreRef.current = restore;
  const serialized = canonical(value);
  const latest = useRef(value);
  latest.current = value;
  const load = async () => {
    try {
      const d = await get<any>(endpoint + "?draft=" + kind);
      state.current.revision = d.revision;
      state.current.saved = d.value ? canonical(d.value) : canonical(latest.current);
      state.current.blocked = false;
      pendingDrafts.delete(key);
      if (d.value) restoreRef.current(d.value);
      setError(""); setReady(true);
    } catch (e: any) { setError(e.message); }
  };
  useEffect(() => { void load(); }, [account, kind]);
  useEffect(() => {
    if (!ready) return;
    const s = state.current;
    s.desired = serialized;
    if (s.desired === s.saved && !s.running) { pendingDrafts.delete(key); return; }
    pendingDrafts.add(key);
    const flush = async () => {
      if (s.running || s.blocked) return;
      s.running = true;
      try {
        while (s.desired !== s.saved) {
          const snapshot = s.desired;
          if (new TextEncoder().encode(snapshot).length > 47000) throw new Error("Draft exceeds the 48 KiB limit.");
          const d = await post({ action: "draft_save", kind, value: JSON.parse(snapshot), revision: s.revision });
          s.revision = d.revision; s.saved = snapshot;
        }
        pendingDrafts.delete(key); setError("");
      } catch (e: any) { s.blocked = true; setError(e.message); }
      finally { s.running = false; }
    };
    void flush();
  }, [ready, serialized]);
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => { if (pendingDrafts.has(key)) { e.preventDefault(); e.returnValue = ""; } };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [key]);
  return { ready, error, reload: () => { if (window.confirm(studioText("Discard local changes and load the saved draft?"))) void load(); } };
}

function DraftNotice({ draft }: { draft: ReturnType<typeof useWorkspaceDraft> }) {
  return draft.error ? <p role="alert">{draft.error} <button onClick={draft.reload}>{studioText("Reload saved draft")}</button></p> : null;
}

function AssistantThreads({ workspace, account }: { workspace: string; account: string }) {
  const { get: apiGet, post } = scoped(account);
  const [threads, setThreads] = useState<any[]>([]);
  const [threadFilter, setThreadFilter] = useState("");
  const [thread, setThread] = useState<Thread | null>(null);
  const [commands, setCommands] = useState<Record<string, string>>({});
  const [enabled, setEnabled] = useState(false);
  const [budget, setBudget] = useState<any>(null);
  const [query, setQuery] = useState("");
  const [refs, setRefs] = useState<Ref[]>([]);
  const [attached, setAttached] = useState<Ref[]>([]);
  const [command, setCommand] = useState("search");
  const [args, setArgs] = useState('{"query":""}');
  const [question, setQuestion] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const refresh = async (id?: string) => {
    const data = await apiGet<any>(endpoint);
    setThreads(data.threads); setCommands(data.commands); setEnabled(data.model_enabled); setBudget(data.model_budget);
    if (id) setThread(await apiGet<Thread>(endpoint + "?id=" + encodeURIComponent(id)));
  };
  useEffect(() => { refresh().catch(e => setError(e.message)); }, []);
  useEffect(() => {
    if (!thread?.turns.some(t => t.status === "running")) return;
    const timer = window.setInterval(() => {
      if (!document.hidden) apiGet<Thread>(endpoint + "?id=" + thread.id).then(setThread).catch(e => setError(e.message));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [thread?.id, thread?.turns.some(t => t.status === "running")]);
  const act = async (body: object, select?: boolean) => {
    setBusy(true); setError("");
    try {
      const result = await post(body);
      const id = select ? result.id : thread?.id;
      await refresh(id);
      return result;
    } catch (e: any) { setError(e.message); return null; }
    finally { setBusy(false); }
  };
  const create = () => { setAttached([]); setRefs([]); void act({ action: "create" }, true); };
  const execute = async () => {
    if (!thread) return;
    try {
      const input = JSON.parse(args);
      let approval_id;
      if (["draft_seed", "draft_strategy", "create_test", "run_task"].includes(command)) {
        const approval = await act({ action: "approval", id: thread.id, command, args: input });
        if (!approval || !window.confirm(studioText("Approve this local draft only? No job will be launched."))) return;
        approval_id = approval.id;
      }
      await act({ action: "command", id: thread.id, command, args: input, approval_id, request_id: uid() });
    } catch { setError("Enter valid JSON arguments."); }
  };
  const search = async () => {
    if (!thread) return;
    const result = await act({ action: "command", id: thread.id, command: "search",
      args: { query }, request_id: uid() });
    if (result) setRefs(Array.isArray(result.result) ? result.result : []);
  };
  return <section className="assistant-section">
    <input aria-label={studioText("Search thread names")} placeholder={studioText("Search threads")} value={threadFilter} onChange={e => setThreadFilter(e.target.value)} />
    <div className="assistant-row"><button onClick={create}>{studioText("New thread")}</button>
      <select aria-label={studioText("Select assistant thread")} value={thread?.id || ""} onChange={e => {
        setAttached([]); setRefs([]); refresh(e.target.value).catch(err => setError(err.message));
      }}><option value="">{studioText("Select thread")}</option>{threads.filter(t => t.name.toLowerCase().includes(threadFilter.toLowerCase())).map(t => <option key={t.id} value={t.id}>{t.pinned ? "★ " : ""}{t.name}</option>)}</select></div>
    {thread && <>
      <div className="assistant-row">
        <select aria-label={studioText("Assistant permission mode")} value={thread.mode} onChange={e => void act({ action: "update", id: thread.id, mode: e.target.value })}>
          {["Ask", "Plan", "Edit", "Run"].map(m => <option key={m} value={m}>{studioText(m)}</option>)}
        </select>
        <button onClick={() => { const name = window.prompt(studioText("Thread name"), thread.name); if (name) void act({ action: "update", id: thread.id, name }); }}>{studioText("Rename")}</button>
        <button onClick={() => void act({ action: "update", id: thread.id, pinned: !thread.pinned })}>{thread.pinned ? studioText("Unpin") : studioText("Pin")}</button>
        <button onClick={() => { setAttached([]); void act({ action: "fork", id: thread.id }, true); }}>{studioText("Fork")}</button>
      </div>
      <p className="muted">{workspace} · {thread.mode === "Ask" || thread.mode === "Plan" ? studioText("Read-only") : studioText("Local drafts require approval")}</p>
      <div className="assistant-row"><input placeholder={studioText("@run, @chart, @file, @trade, @study")} value={query} onChange={e => setQuery(e.target.value)} />
        <button disabled={busy} onClick={() => void search()}>{studioText("Search")}</button></div>
      {refs.map((r, i) => <div className="assistant-ref" key={i}>
        <span>@{r.kind} {r.id}<small>{r.as_of || studioText("as of unavailable")} · {r.size_bytes ?? studioText("unknown")}{studioText(" bytes · ")}{r.scope || studioText("metadata")}</small></span>
        {r.sha256 && <button onClick={() => { if (!attached.some(a => a.id === r.id)) setAttached([...attached, r]); }}>{studioText("Attach")}</button>}
        {r.sha256 && <button onClick={() => void act({ action: "command", id: thread.id, command: "open", args: r, request_id: uid() })}>{studioText("Open")}</button>}
      </div>)}
      {attached.map((r, i) => <button key={i} onClick={() => setAttached(attached.filter(a => a !== r))}>{studioText("Remove @")}{r.kind}</button>)}
      <div className="assistant-row"><select aria-label={studioText("Typed tool")} value={command} onChange={e => setCommand(e.target.value)}>
        {Object.keys(commands).filter(c => c !== "search").map(c => <option key={c}>{c}</option>)}
      </select><button disabled={busy} onClick={() => void execute()}>{studioText("Run tool")}</button></div>
      <small>{commands[command]}</small>
      <textarea aria-label={studioText("Tool arguments JSON")} value={args} onChange={e => setArgs(e.target.value)} rows={3} />
      <textarea aria-label={studioText("Assistant question")} placeholder={studioText("Ask a question about attached sources")} value={question} onChange={e => setQuestion(e.target.value)} rows={3} />
      <div className="assistant-row">
        <button disabled={!enabled || !question || busy || !["Ask", "Plan"].includes(thread.mode)}
          onClick={() => void act({ action: "model", id: thread.id, question, references: attached })}>{studioText("Ask local model")}</button>
        <button onClick={() => void act({ action: "stop", id: thread.id })}>{studioText("Stop")}</button>
        <button onClick={() => void act({ action: "resume", id: thread.id })}>{studioText("Resume")}</button>
      </div>
      {!enabled && <small>{studioText("Local model disabled. Search and typed tools remain available.")}</small>}
      {budget && <small>{studioText("Local CPU · ")}{budget.context_bytes}{studioText(" byte context · ")}{budget.timeout_seconds}{studioText("s timeout")}</small>}
      <div aria-live="polite">{thread.turns.map(t => <article className="assistant-turn" key={t.id}>
        <b>{t.command || studioText("Local answer")} · {t.status}</b>
        {t.question && <p>{t.question}</p>}
        <pre>{t.text ?? pretty(t.result)}</pre>
        {t.checklist && <ul>{t.checklist.map((x: string) => <li key={x}>{x}</li>)}</ul>}
      </article>)}</div>
    </>}
    {error && <p role="alert">{studioText(error)}</p>}
  </section>;
}

function Notebook({ account }: { account: string }) {
  const { get: apiGet, post } = scoped(account);
  const [name, setName] = useState("workspace");
  const [revision, setRevision] = useState<string | null>(null);
  const [cells, setCells] = useState<any[]>([]);
  const [output, setOutput] = useState<any>(null);
  const [error, setError] = useState("");
  const [dataPath, setDataPath] = useState("data/example.csv");
  const [columns, setColumns] = useState("close");
  const [limit, setLimit] = useState(100);
  const [text, setText] = useState("# Notes");
  const [loaded, setLoaded] = useState(false);
  const [loadedName, setLoadedName] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [dirty, setDirty] = useState(false);
  const generation = useRef(0);
  useEffect(() => () => { generation.current += 1; }, [account]);
  const draft = useWorkspaceDraft(account, "notebook",
    { name, loadedName, revision, cells, dataPath, columns, limit, text, loaded, dirty }, v => {
      setName(v.name); setRevision(v.revision); setCells(v.cells); setDataPath(v.dataPath);
      setLoadedName(v.loadedName ?? (v.loaded ? v.name : null));
      setColumns(v.columns); setLimit(v.limit); setText(v.text); setLoaded(v.loaded); setDirty(Boolean(v.dirty));
    });
  const act = async (fn: () => Promise<any>) => {
    setError(""); try { return await fn(); } catch (e: any) { setError(e.message); return null; }
  };
  const load = async () => {
    if (loading || saving) return;
    if (dirty && !window.confirm(studioText("Replace the current notebook draft with the saved notebook?"))) return;
    const requestedName = name;
    generation.current += 1;
    setLoading(true);
    try {
      const d = await act(() => apiGet<any>(endpoint + "?notebook=" + encodeURIComponent(requestedName)));
      if (d) {
        setCells(d.cells); setRevision(d.revision); setLoadedName(requestedName);
        setLoaded(true); setOutput(null); setDirty(false);
      } else { setLoaded(false); setLoadedName(null); }
    } finally { setLoading(false); }
  };
  const add = (type: string) => {
    try {
      const previous = [...cells].reverse().find(c => c.type === "query");
      if (type === "chart" && !previous) throw new Error("Add a query first.");
      const cell = { id: uid(), type, depends: type === "chart" ? [previous.id] : [],
        ...(type === "query" ? { query: { path: dataPath, columns: columns.split(",").map(c => c.trim()).filter(Boolean), limit } }
          : type === "markdown" ? { text } : {}) };
      generation.current += 1;
      setCells([...cells, cell]); setOutput(null); setDirty(true);
    } catch (e: any) { setError(e.message); }
  };
  const save = async () => {
    if (loading || saving || !loadedName || name !== loadedName) return;
    generation.current += 1;
    setSaving(true);
    try {
      const d = await act(() => post({ action: "notebook_save", name: loadedName, cells, revision }));
      if (d) { setRevision(d.revision); setOutput(null); setDirty(false); }
    } finally { setSaving(false); }
  };
  const run = async (id: string) => {
    if (!loadedName || name !== loadedName || !revision || dirty) return;
    const current = ++generation.current;
    setError(""); setOutput(null);
    try {
      const d = await post({ action: "notebook_run", name: loadedName, revision, cell_id: id });
      if (current !== generation.current) return;
      if (d?.result) {
        const stale = await post({ action: "stale", view: d.result });
        if (current !== generation.current) return;
        if (stale?.stale) { setError("Upstream changed. Run again."); return; }
      }
      setOutput(d);
    } catch (e: any) {
      if (current === generation.current) setError(e.message);
    }
  };
  const values: number[] = (output?.result?.rows || []).map((r: any) => Number(Object.values(r)[0])).filter(Number.isFinite);
  const max = Math.max(1, ...values.map(Math.abs));
  return <section className="assistant-section">
    <DraftNotice draft={draft} />
    {!draft.ready && <p>{studioText("Loading workspace draft…")}</p>}
    {draft.ready && <>
    <div className="assistant-row"><input value={name} disabled={loading || saving} onChange={e => {
      generation.current += 1; setName(e.target.value); setOutput(null);
    }} aria-label={studioText("Notebook name")} />
      <button disabled={loading || saving} onClick={() => void load()}>{studioText("Open notebook")}</button></div>
    {loading && <p role="status">{studioText("Loading notebook…")}</p>}
    {loaded && !loading && name !== loadedName && <p>{studioText("Open the entered notebook to edit it.")}</p>}
    {loaded && !loading && name === loadedName && <fieldset disabled={saving} style={{ border: 0, padding: 0, margin: 0, minWidth: 0 }}>
      <p className="muted">{studioText("Opening never runs cells. Snapshot views are not research evidence.")}</p>
      <textarea aria-label={studioText("Markdown cell")} value={text} onChange={e => setText(e.target.value)} rows={3} />
      <button onClick={() => add("markdown")}>{studioText("Add Markdown")}</button>
      <label>{studioText("CSV snapshot ")}<input value={dataPath} onChange={e => setDataPath(e.target.value)} /></label>
      <label>{studioText("Columns, comma separated ")}<input value={columns} onChange={e => setColumns(e.target.value)} /></label>
      <label>{studioText("Row limit ")}<input type="number" min={1} max={1000} value={limit} onChange={e => setLimit(Number(e.target.value))} /></label>
      <div className="assistant-row"><button onClick={() => add("query")}>{studioText("Add query")}</button><button onClick={() => add("chart")}>{studioText("Add chart")}</button>
        <button onClick={() => void save()}>{studioText("Save cells")}</button></div>
      {cells.map((c, i) => <article className="assistant-turn" key={c.id}><b>{i + 1} · {c.type}</b>
        <small>{studioText("Depends on ")}{c.depends?.map((d: string) => cells.findIndex(x => x.id === d) + 1).join(", ") || studioText("none")}</small>
        <pre>{c.type === "markdown" ? c.text : pretty(c.query || c.depends)}</pre>
        <button disabled={dirty || !revision} onClick={() => void run(c.id)}>{studioText("Run saved cell")}</button>
        <button onClick={() => {
          if (cells.some(x => x.depends?.includes(c.id))) { setError("Remove dependent cells first."); return; }
          generation.current += 1;
          setCells(cells.filter(x => x.id !== c.id)); setOutput(null); setDirty(true);
        }}>{studioText("Remove")}</button>
      </article>)}
      {values.length > 1 && <svg aria-label={studioText("Snapshot chart")} viewBox="0 0 300 90" role="img">
        <polyline fill="none" stroke="currentColor" points={values.map((v, i) => `${i * 300 / (values.length - 1)},${45 - v / max * 40}`).join(" ")} />
      </svg>}
      {output && <pre>{pretty(output)}</pre>}
    </fieldset>}
    </>}
    {error && <p role="alert">{studioText(error)}</p>}
  </section>;
}

function NoteEditor({ account }: { account: string }) {
  const { post } = scoped(account);
  const editorRef = useRef<HTMLTextAreaElement>(null);
  const sourceRequest = useRef(0);
  const sourceListRequest = useRef(0);
  const [targetLine, setTargetLine] = useState<number | null>(null);
  const [path, setPath] = useState("logs/studio/notes/");
  const [note, setNote] = useState<any>(null);
  const [content, setContent] = useState("");
  const [preview, setPreview] = useState<any>(null);
  const [sourcePreview, setSourcePreview] = useState<any>(null);
  const [sourceRevisions, setSourceRevisions] = useState<{ id: string; path: string; state: string }[]>([]);
  const [revision, setRevision] = useState("");
  const [selected, setSelected] = useState<number[]>([]);
  const [error, setError] = useState("");
  const [tree, setTree] = useState<Ref[]>([]);
  const [browse, setBrowse] = useState<{ directory: string; parent: string | null; directories: string[] } | null>(null);
  const [search, setSearch] = useState("");
  const [check, setCheck] = useState("");
  const [task, setTask] = useState("studio_security");
  const [edited, setEdited] = useState(false);
  useEffect(() => {
    if (targetLine === null || !editorRef.current) return;
    const offset = content.split("\n").slice(0, targetLine - 1).reduce((n, line) => n + line.length + 1, 0);
    editorRef.current.focus();
    editorRef.current.setSelectionRange(offset, offset);
    setTargetLine(null);
  }, [content, targetLine]);
  const draft = useWorkspaceDraft(account, "editor", { path, note: note ? {
    sha256: note.sha256, path: note.path, read_only: note.read_only, source_path: note.source_path,
    symbols: note.symbols?.slice(0, 100), diagnostics: note.diagnostics
  } : null, content: note?.read_only ? "" : content, revision, edited }, v => {
    setPath(v.path); setNote(v.note); setContent(v.content); setRevision(v.revision);
    setEdited(Boolean(v.edited));
    sourceRequest.current += 1;
    setPreview(null); setSourcePreview(null); setCheck("");
    if (v.note?.read_only) {
      void post({ action: "editor_read", path: v.path }).then(n => {
        setNote(n); setContent(n.content);
      }).catch(e => setError(e.message));
    }
  });
  const act = async (body: object) => {
    setError(""); try { return await post(body); } catch (e: any) { setError(e.message); return null; }
  };
  const refreshSourceRevisions = async () => {
    const request = ++sourceListRequest.current;
    const r = await act({ action: "source_revisions" });
    if (r && request === sourceListRequest.current) setSourceRevisions(r.revisions);
  };
  useEffect(() => {
    setSourceRevisions([]);
    setSourcePreview(null);
    void refreshSourceRevisions();
    return () => { sourceListRequest.current += 1; sourceRequest.current += 1; };
  }, [account]);
  const openDirectory = async (directory: string) => {
    const r = await act({ action: "editor_tree", directory });
    if (r) { setBrowse(r); setTree(r.sources); }
  };
  const read = async (target = path, force = false, line?: number) => {
    if (!force && edited && !window.confirm(studioText("Replace the current editor draft?"))) return;
    const n = await act({ action: "editor_read", path: target });
    if (n) { sourceRequest.current += 1; setPath(target); setNote(n); setContent(n.content); setPreview(null); setSourcePreview(null); setCheck(""); setEdited(false); setTargetLine(line ?? null); }
  };
  const diff = async () => {
    const p = await act({ action: "editor_preview", path: note.path, sha256: note.sha256, content });
    if (p) { setPreview(p); setSelected(p.hunks.map((_: any, i: number) => i)); }
  };
  return <section className="assistant-section">
    <DraftNotice draft={draft} />
    {!draft.ready && <p>{studioText("Loading workspace draft…")}</p>}
    {draft.ready && <>
    <p>{studioText("Copy source to a private draft, then review changes before applying them to a clean tracked file.")}</p>
    <div className="assistant-row"><input aria-label={studioText("Source search")} value={search} onChange={e => setSearch(e.target.value)} />
      <button onClick={async () => { const r = await act({ action: "editor_tree", query: search }); if (r) { setBrowse(null); setTree([...r.sources, ...r.notes]); } }}>{studioText("Search files")}</button>
      <button disabled={!search.trim()} onClick={async () => {
        const r = await act({ action: "editor_tree", query: "symbol:" + search.trim() });
        if (r) { setBrowse(null); setTree(r.sources); }
      }}>{studioText("Search symbols")}</button>
      <button onClick={() => void openDirectory("")}>{studioText("Browse source tree")}</button></div>
    {browse && <nav aria-label={studioText("Source directories")}>
      <p>{browse.directory || studioText("Source packages")}</p>
      {browse.parent !== null && <button onClick={() => void openDirectory(browse.parent!)}>{studioText("Parent directory")}</button>}
      {browse.directories.map(d => <button key={d} onClick={() => void openDirectory(d)}>{d}</button>)}
    </nav>}
    {tree.map(r => <div key={r.id}>
      <button onClick={() => void read(r.id)}>{r.id}</button>
      {r.matches?.map(s => <button key={s.line + ":" + s.name} onClick={() => void read(r.id, false, s.line)}>{s.name}:{s.line}</button>)}
    </div>)}
    <h3>{studioText("Task terminal")}</h3>
    <div className="assistant-row"><select aria-label={studioText("Registered task")} value={task} onChange={e => setTask(e.target.value)}>
      <option value="studio_security">{studioText("Studio security contract")}</option><option value="studio_replay">{studioText("Studio replay contract")}</option>
    </select><button onClick={async () => {
      if (!window.confirm(studioText("Run this fixed Studio contract test?"))) return;
      const thread = await act({ action: "create", mode: "Run", name: "Task terminal" });
      if (!thread) return;
      const args = { task };
      const approval = await act({ action: "approval", id: thread.id, command: "run_task", args });
      if (!approval) return;
      const result = await act({ action: "command", id: thread.id, command: "run_task", args, approval_id: approval.id, request_id: uid() });
      if (result) setCheck(pretty(result.result));
    }}>{studioText("Run registered test")}</button></div>
    {check && <pre aria-label={studioText("Task output")}>{check}</pre>}
    <div className="assistant-row"><input aria-label={studioText("Note path")} value={path} onChange={e => setPath(e.target.value)} />
      <button onClick={() => void read()}>{studioText("Open note")}</button></div>
    {note && <>
      <textarea ref={editorRef} aria-label={studioText("Note editor")} rows={12} readOnly={note.read_only} value={content} onChange={e => { sourceRequest.current += 1; setContent(e.target.value); setPreview(null); setSourcePreview(null); setEdited(true); }} />
      <small>{note.symbols?.map((s: any) => `${s.name}:${s.line}`).join(" · ")}</small>
      {/\.(tsx?|css|rs)$/.test(note.path) && <small>{studioText("Syntax diagnostics and symbol navigation are available for Python files.")}</small>}
      <pre>{note.diagnostics?.length ? pretty(note.diagnostics) : ""}</pre>
      {note.read_only ? <button onClick={async () => {
        const n = await act({ action: "editor_copy", path: note.path, sha256: note.sha256 });
        if (n) { setPath(n.path); setNote(n); setContent(n.content); setEdited(false); }
      }}>{studioText("Copy to draft")}</button> : <>
        <button onClick={() => void diff()}>{studioText("Preview diff")}</button>
      {note.path.endsWith(".py") && <button onClick={async () => {
          const r = await act({ action: "editor_check", path: note.path }); if (r) setCheck(r.output);
        }}>{studioText("Check saved Python syntax")}</button>}
        {note.source_path && <button disabled={edited} onClick={async () => {
          const request = ++sourceRequest.current;
          const r = await act({ action: "source_preview", path: note.path });
          if (r && request === sourceRequest.current) setSourcePreview(r);
        }}>{studioText("Preview source changes")}</button>}
        {check && <pre>{check}</pre>}
      </>}
    </>}
    {preview && <><pre>{preview.diff}</pre>
      {preview.diagnostics?.length > 0 && <p role="status">{studioText("Proposed syntax diagnostics · ")}{pretty(preview.diagnostics)}</p>}
      {preview.hunks.map((_: any, i: number) => <label key={i}><input type="checkbox" checked={selected.includes(i)}
        onChange={e => setSelected(e.target.checked ? [...selected, i] : selected.filter(x => x !== i))} />{studioText(" Change ")}{i + 1}</label>)}
      <button disabled={!selected.length} onClick={async () => {
        const r = await act({ action: "editor_apply", proposal: preview.id, hunks: selected });
        if (r) { setRevision(r.revision); setPreview(null); await read(note.path, true); }
      }}>{studioText("Apply selected changes")}</button></>}
    {revision && <button onClick={async () => {
      if (await act({ action: "editor_undo", revision })) { setRevision(""); await read(path, true); }
    }}>{studioText("Undo owned revision")}</button>}
    {sourcePreview && <div>
      <p>{studioText("Source proposal for ")}{sourcePreview.path}</p><pre>{sourcePreview.diff}</pre>
      <button onClick={async () => {
        if (!window.confirm(studioText("Apply this reviewed change to the tracked source file?"))) return;
        const r = await act({ action: "source_apply", proposal: sourcePreview.id });
        if (r) setSourcePreview(null);
        await refreshSourceRevisions();
      }}>{studioText("Apply reviewed source change")}</button>
    </div>}
    {sourceRevisions.map(r => <div key={r.id}>
      <p>{studioText("Source revision ")}{r.path} · {r.state}</p>
      <button onClick={async () => {
        if (!window.confirm(studioText("Undo this owned source revision?"))) return;
        await act({ action: "source_undo", revision: r.id });
        await refreshSourceRevisions();
      }}>{studioText("Undo owned source revision")}</button>
    </div>)}
    </>}
    {error && <p role="alert">{studioText(error)}</p>}
  </section>;
}

export function AssistantPanel({ account, workspace, onClose }: Props) {
  const { post } = scoped(account);
  const [page, setPage] = useState("Assistant");
  const [maintenance, setMaintenance] = useState<StudioMessage | string>("");
  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    const close = (e: KeyboardEvent) => { if (e.key === "Escape" && confirmLeaveDrafts()) onClose(); };
    document.addEventListener("keydown", close);
    document.getElementById("close-workspace-tools")?.focus();
    return () => { document.removeEventListener("keydown", close); previous?.focus(); };
  }, []);
  return <aside className="assistant-drawer" aria-label={studioText("Local workspace tools")}>
    <div className="assistant-row"><strong>{studioText("Local workspace tools")}</strong><button id="close-workspace-tools" onClick={() => { if (confirmLeaveDrafts()) onClose(); }}>{studioText("Close")}</button></div>
    <nav className="assistant-row">{["Assistant", "Notebook", "Editor", "Recovery"].map(p =>
      <button aria-pressed={page === p} key={p} onClick={() => { if (p === page || confirmLeaveDrafts()) setPage(p); }}>{studioText(p)}</button>)}</nav>
    {page === "Assistant" ? <AssistantThreads workspace={workspace} account={account} /> : page === "Notebook" ? <Notebook account={account} />
      : page === "Editor" ? <NoteEditor account={account} /> : <section className="assistant-section">
        <h3>{studioText("Offline recovery")}</h3>
        <p>{studioText("Export browser preferences in Settings → Privacy first. Stop every Studio instance before backing up.")}</p>
        <pre>python -m qrl.studio.recovery backup REPO NEW_BACKUP --offline</pre>
        <p>{studioText("Restore into a new directory and verify the checksums. Keep the original workspace unchanged.")}</p>
        <pre>python -m qrl.studio.recovery restore NEW_BACKUP NEW_DIRECTORY</pre>
        <button onClick={async () => {
          try { const r = await post({ action: "rebuild_index" }); setMaintenance({ key: "Indexed {0} run manifests.", values: [r.count] }); }
          catch (e: any) { setMaintenance(e.message); }
        }}>{studioText("Rebuild run metadata index")}</button>
        <p role="status">{typeof maintenance === "string" ? studioText(maintenance) : studioText(maintenance.key, maintenance.values)}</p>
        <p>{studioText("See deploy/studio/README.md for upgrade and rollback instructions.")}</p>
      </section>}
    <small>{studioText("Workspace ")}{account}</small>
  </aside>;
}
