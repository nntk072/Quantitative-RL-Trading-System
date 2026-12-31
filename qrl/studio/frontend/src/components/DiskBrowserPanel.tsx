import { studioText } from "../i18n";
import React, { useEffect, useRef, useState } from "react";
import { apiGet, apiPost } from "../api";
import { VirtualTableBody } from "./VirtualTableBody";

interface Props {
  onLoadCsvToChart: (relPath: string, symbol: string) => void;
  onAttachCheckpoint?: (relPath: string) => void;
  onToast?: (msg: string, level?: string) => void;
}

function fmtSize(bytes: number): string {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function entryBadge(item: any): { label: string; cls: string } {
  if (item.is_dir) return { label: "DIR", cls: "disk-kind-dir" };
  if (item.is_secret) return { label: "LOCK", cls: "disk-kind-lock" };
  if (item.kind === "csv_bars") return { label: "CSV", cls: "disk-kind-csv" };
  if (item.kind === "checkpoint") return { label: "AI", cls: "disk-kind-ai" };
  if (item.kind === "duckdb") return { label: "DB", cls: "disk-kind-db" };
  return { label: "FILE", cls: "disk-kind-file" };
}

export const DiskBrowserPanel: React.FC<Props> = ({
  onLoadCsvToChart,
  onAttachCheckpoint,
  onToast,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const listingScrollRef = useRef<HTMLDivElement | null>(null);
  const listingGeneration = useRef(0);
  const [summary, setSummary] = useState<any>(null);
  const [scope, setScope] = useState<"workspace" | "scratch_root">("workspace");
  const [listing, setListing] = useState<any>(null);
  const [filter, setFilter] = useState("");
  const [dragging, setDragging] = useState(false);

  const [newMode, setNewMode] = useState<"folder" | "file" | "pull" | null>(null);
  const [newName, setNewName] = useState("");
  const [pullSource, setPullSource] = useState("demo");
  const [pullSymbol, setPullSymbol] = useState("US100.cash");
  const [pullTf, setPullTf] = useState("M15");

  const [editorPath, setEditorPath] = useState<string | null>(null);
  const [editorText, setEditorText] = useState("");
  const [editorReadOnly, setEditorReadOnly] = useState(false);
  const [saving, setSaving] = useState(false);

  const [selected, setSelected] = useState<string[]>([]);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [renamingPath, setRenamingPath] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [sortBy, setSortBy] = useState<"name" | "size" | "modified">("name");
  const [sortAsc, setSortAsc] = useState(true);
  const [showHidden, setShowHidden] = useState(false);

  const currentDir = String(listing?.current_path || "");

  const loadSummary = () => apiGet("/api/disk/summary").then(setSummary).catch(() => {});

  const loadDir = (path = currentDir, targetScope = scope) => {
    const generation = ++listingGeneration.current;
    apiGet(`/api/disk/list?scope=${targetScope}&path=${encodeURIComponent(path)}`)
      .then((d) => {
        if (generation !== listingGeneration.current) return;
        setListing(d);
        setSelected([]);
        setConfirmDelete(false);
        setRenamingPath(null);
      })
      .catch((e: any) => {
        if (generation === listingGeneration.current) onToast?.(e.message, "warn");
      });
  };

  useEffect(() => {
    loadSummary();
    loadDir("", scope);
    setEditorPath(null);
    return () => { listingGeneration.current++; };
  }, [scope]);

  const openFile = (relPath: string) => {
    apiGet(`/api/disk/preview?scope=${scope}&path=${encodeURIComponent(relPath)}`)
      .then((d) => {
        setEditorPath(d.rel_path);
        setEditorText(d.content || "");
        setEditorReadOnly(scope !== "workspace" || Boolean(d.truncated));
      })
      .catch((e: any) => onToast?.(e.message, "warn"));
  };

  const saveFile = async () => {
    if (!editorPath || editorReadOnly) return;
    setSaving(true);
    try {
      const res = await apiPost("/api/disk/write", { rel_path: editorPath, content: editorText });
      onToast?.(studioText("Saved {0} ({1})", [res.rel_path, fmtSize(res.size_bytes)]), "ok");
      loadDir(currentDir);
      loadSummary();
    } catch (e: any) {
      onToast?.(e.message, "warn");
    } finally {
      setSaving(false);
    }
  };

  const createFolder = async () => {
    if (!newName.trim()) return;
    const rel = currentDir ? `${currentDir}/${newName.trim()}` : newName.trim();
    try {
      await apiPost("/api/disk/mkdir", { rel_path: rel });
      setNewName("");
      setNewMode(null);
      loadDir(currentDir);
      onToast?.(studioText("Created folder {0}/", [rel]), "ok");
    } catch (e: any) {
      onToast?.(e.message, "warn");
    }
  };

  const createNewFile = () => {
    if (!newName.trim()) return;
    const rel = currentDir ? `${currentDir}/${newName.trim()}` : newName.trim();
    setEditorPath(rel);
    setEditorText("");
    setEditorReadOnly(false);
    setNewName("");
    setNewMode(null);
  };

  const pullMarketData = async () => {
    try {
      const res = await apiPost("/api/data/download-local", {
        source: pullSource,
        symbol: pullSymbol,
        timeframe: pullTf,
        limit: 500,
      });
      setNewMode(null);
      onToast?.(studioText("Archived {0} bars → {1}", [res.bar_count, res.path]), "ok");
      loadSummary();
      if (scope === "workspace") loadDir("data/studio_archive", "workspace");
    } catch (e: any) {
      onToast?.(e.message, "warn");
    }
  };

  const uploadBrowserFile = async (file: File) => {
    if (scope !== "workspace") {
      onToast?.(studioText("Switch to Workspace scope to upload files."), "warn");
      return;
    }
    return new Promise<void>((resolve) => {
      const reader = new FileReader();
      reader.onload = async () => {
        try {
          const result = String(reader.result || "");
          const b64 = result.includes(",") ? result.split(",")[1] : result;
          const res = await apiPost("/api/disk/upload", {
            dest_dir: currentDir,
            filename: file.name,
            content_base64: b64,
          });
          onToast?.(studioText("Uploaded {0} ({1})", [res.rel_path, fmtSize(res.size_bytes)]), "ok");
        } catch (e: any) {
          onToast?.(e.message, "warn");
        } finally {
          resolve();
        }
      };
      reader.readAsDataURL(file);
    });
  };

  const uploadMultipleFiles = async (fileList: FileList | File[]) => {
    const arr = Array.from(fileList);
    for (const f of arr) {
      await uploadBrowserFile(f);
    }
    if (arr.length) {
      loadDir(currentDir);
      loadSummary();
    }
  };

  const deleteSelected = async () => {
    if (!selected.length) return;
    try {
      const res = await apiPost("/api/disk/delete", { paths: selected });
      const errCount = Array.isArray(res.errors) ? res.errors.length : 0;
      onToast?.(
        errCount > 0
          ? `Deleted ${res.deleted_count} item(s); ${errCount} refused (${res.errors[0]?.error})`
          : `Deleted ${res.deleted_count} item(s)`,
        errCount > 0 ? "warn" : "ok"
      );
      setSelected([]);
      setConfirmDelete(false);
      loadDir(currentDir);
      loadSummary();
    } catch (e: any) {
      onToast?.(e.message, "warn");
      setConfirmDelete(false);
    }
  };

  const submitRename = async (relPath: string) => {
    if (!renameValue.trim()) return;
    try {
      const res = await apiPost("/api/disk/rename", { rel_path: relPath, new_name: renameValue.trim() });
      onToast?.(studioText("Renamed → {0}", [res.new_path]), "ok");
      setRenamingPath(null);
      setRenameValue("");
      loadDir(currentDir);
      loadSummary();
    } catch (e: any) {
      onToast?.(e.message, "warn");
    }
  };

  const toggleSort = (col: "name" | "size" | "modified") => {
    if (sortBy === col) setSortAsc((v) => !v);
    else {
      setSortBy(col);
      setSortAsc(col === "name");
    }
  };

  const downloadFile = (relPath: string) => {
    const url = `/api/disk/download?scope=${scope}&path=${encodeURIComponent(relPath)}`;
    const a = document.createElement("a");
    a.href = url;
    a.download = relPath.split("/").pop() || "download";
    a.click();
  };

  const entries: any[] = (listing?.entries || [])
    .filter((e: any) => {
      const nm = String(e.name || "");
      if (!showHidden && (nm.startsWith(".") || nm === "__pycache__")) return false;
      return !filter.trim() ? true : nm.toLowerCase().includes(filter.trim().toLowerCase());
    })
    .slice()
    .sort((a: any, b: any) => {
      if (Boolean(a.is_dir) !== Boolean(b.is_dir)) return a.is_dir ? -1 : 1;
      let cmp = 0;
      if (sortBy === "size") cmp = Number(a.size_bytes || 0) - Number(b.size_bytes || 0);
      else if (sortBy === "modified") cmp = String(a.modified_utc || "").localeCompare(String(b.modified_utc || ""));
      else cmp = String(a.name || "").toLowerCase().localeCompare(String(b.name || "").toLowerCase());
      return sortAsc ? cmp : -cmp;
    });

  const selectablePaths = entries.filter((e) => !e.is_secret).map((e) => String(e.rel_path));
  const allSelected = selectablePaths.length > 0 && selectablePaths.every((p) => selected.includes(p));

  return (
    <div
      className={`dock-pane-pad ${dragging ? "disk-drag-active" : ""}`}
      id="disk-browser-panel"
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (e.dataTransfer.files?.length) uploadMultipleFiles(e.dataTransfer.files);
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6, gap: 6, flexWrap: "wrap" }}>
        <b>{studioText("Workspace & Linux Disk")}</b>
        <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
          <button className={`btn btn-sm ${scope === "workspace" ? "" : "btn-sec"}`} onClick={() => setScope("workspace")}>{studioText("Workspace")}</button>
          <button className={`btn btn-sm ${scope === "scratch_root" ? "" : "btn-sec"}`} onClick={() => setScope("scratch_root")}>{studioText("Scratch")}</button>
          {scope === "workspace" && (
            <>
              <button className="btn btn-sec btn-sm" id="btn-disk-new-dir" onClick={() => setNewMode(newMode === "folder" ? null : "folder")}>{studioText("+ Dir")}</button>
              <button className="btn btn-sec btn-sm" onClick={() => setNewMode(newMode === "file" ? null : "file")}>{studioText("+ File")}</button>
              <button className="btn btn-ok btn-sm" onClick={() => fileInputRef.current?.click()}>{studioText("Upload")}</button>
              <button className="btn btn-sec btn-sm" onClick={() => setNewMode(newMode === "pull" ? null : "pull")}>{studioText("Fetch Data")}</button>
              {selected.length > 0 && (
                <button
                  id="btn-disk-delete-selected"
                  className="btn btn-bad btn-sm"
                  onClick={() => setConfirmDelete(true)}
                >{studioText("Delete Selected (")}{selected.length})
                </button>
              )}
              <input
                ref={fileInputRef}
                type="file"
                multiple
                style={{ display: "none" }}
                onChange={(e) => {
                  if (e.target.files?.length) uploadMultipleFiles(e.target.files);
                  e.target.value = "";
                }}
              />
            </>
          )}
          <button className="btn btn-sec btn-sm" onClick={() => { loadSummary(); loadDir(currentDir); }}>↻</button>
        </div>
      </div>

      {confirmDelete && selected.length > 0 && (
        <div className="banner banner-warn" id="disk-delete-confirm-bar" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, marginBottom: 6 }}>
          <span>{studioText("Delete ")}<b>{selected.length}</b>{studioText(" selected item(s) permanently? (Protected repo/secret paths are refused.)")}</span>
          <div style={{ display: "flex", gap: 5 }}>
            <button id="btn-disk-confirm-delete" className="btn btn-bad btn-sm" onClick={deleteSelected}>{studioText("Confirm Delete (")}{selected.length})
            </button>
            <button className="btn btn-sec btn-sm" onClick={() => setConfirmDelete(false)}>{studioText("Cancel")}</button>
          </div>
        </div>
      )}

      {newMode === "folder" && (
        <div style={{ display: "flex", gap: 5, marginBottom: 5 }}>
          <input autoFocus value={newName} onChange={(e) => setNewName(e.target.value)} placeholder={studioText("New folder name...")} style={{ flex: 1 }} />
          <button className="btn btn-sm" onClick={createFolder}>{studioText("Create")}</button>
        </div>
      )}
      {newMode === "file" && (
        <div style={{ display: "flex", gap: 5, marginBottom: 5 }}>
          <input autoFocus value={newName} onChange={(e) => setNewName(e.target.value)} placeholder={studioText("e.g. notes.md or strategy.py")} style={{ flex: 1 }} />
          <button className="btn btn-sm" onClick={createNewFile}>{studioText("Open Editor")}</button>
        </div>
      )}
      {newMode === "pull" && (
        <div style={{ display: "flex", gap: 5, flexWrap: "wrap", marginBottom: 5 }}>
          <select value={pullSource} onChange={(e) => setPullSource(e.target.value)}>
            <option value="demo">{studioText("Demo")}</option>
            <option value="binance">{studioText("Binance")}</option>
            <option value="yfinance">{studioText("Yahoo")}</option>
          </select>
          <input value={pullSymbol} onChange={(e) => setPullSymbol(e.target.value)} style={{ width: 92 }} />
          <select value={pullTf} onChange={(e) => setPullTf(e.target.value)}>
            {["S5", "M1", "M5", "M15", "H1", "D1"].map((tf) => <option key={tf} value={tf}>{tf}</option>)}
          </select>
          <button className="btn btn-ok btn-sm" onClick={pullMarketData}>{studioText("Save → data/")}</button>
        </div>
      )}

      {summary?.mounts?.length > 0 && (
        <div className="disk-mounts-grid">
          {summary.mounts.slice(0, 4).map((m: any) => (
            <div key={m.mount} className="disk-mount-card">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5 }}>
                <b>{m.mount}</b>
                <span className="muted">{m.used_pct}%</span>
              </div>
              <div className="bar-track">
                <div
                  className={`bar-fill ${m.used_pct >= 85 ? "bar-fill-warn" : ""}`}
                  style={{ width: `${Math.min(100, m.used_pct)}%` }}
                />
              </div>
              <div className="muted" style={{ fontSize: 9.5, marginTop: 2 }}>
                {m.free_gb}{studioText(" GB free / ")}{m.total_gb}{studioText(" GB (")}{m.fstype})
              </div>
            </div>
          ))}
        </div>
      )}

      {summary?.workspace_folders?.length > 0 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: 4, margin: "5px 0" }}>
          {summary.workspace_folders.map((f: any) => (
            <span
              key={f.name}
              className="badge b-info"
              style={{ cursor: "pointer" }}
              onClick={() => { setScope("workspace"); loadDir(f.name, "workspace"); }}
            >
              {f.name}/ {f.size_mb}{studioText(" MB")}</span>
          ))}
        </div>
      )}

      <div style={{ display: "flex", gap: 4, alignItems: "center", marginBottom: 5 }}>
        <button className="btn btn-sec btn-sm" disabled={!currentDir} onClick={() => loadDir(listing?.parent_path || "")}>↑</button>
        <code className="disk-crumb">/{currentDir}</code>
        <input value={filter} onChange={(e) => setFilter(e.target.value)} placeholder={studioText("Filter...")} style={{ width: 92, padding: "2px 6px", fontSize: 11 }} />
      </div>

      {scope === "workspace" && (
        <div className="disk-dropzone">
        <div className="muted" style={{ fontSize: 10.5, textAlign: "center", padding: "3px 0", borderBottom: "1px dashed var(--border)", display: "flex", justifyContent: "space-between", alignItems: "center", paddingLeft: 6, paddingRight: 6 }}>
          <span>{studioText("Drag & drop files from your computer straight into ")}<code>/{currentDir || ""}</code>{studioText(" (max 25 MB; secrets blocked)")}</span>
          <label style={{ display: "inline-flex", gap: 4, alignItems: "center", cursor: "pointer", whiteSpace: "nowrap" }}>
            <input type="checkbox" checked={showHidden} onChange={(e) => setShowHidden(e.target.checked)} />{studioText("Show hidden")}</label>
        </div>
        </div>
      )}

      <div className="scroll-box virtual-table-scroll" ref={listingScrollRef} tabIndex={0} aria-label={studioText("Directory listing")}>
        <table className="grid" aria-rowcount={entries.length + 1}>
          <thead>
            <tr>
              {scope === "workspace" && (
                <th style={{ width: 28, textAlign: "center" }}>
                  <input
                    id="chk-disk-select-all"
                    type="checkbox"
                    checked={allSelected}
                    onChange={(e) => setSelected(e.target.checked ? selectablePaths : [])}
                    title={studioText("Select all items")}
                  />
                </th>
              )}
              <th className="disk-sort-th" onClick={() => toggleSort("name")}>{studioText("Name ")}{sortBy === "name" ? (sortAsc ? "▲" : "▼") : ""}
              </th>
              <th className="disk-sort-th" style={{ textAlign: "right" }} onClick={() => toggleSort("size")}>{studioText("Size ")}{sortBy === "size" ? (sortAsc ? "▲" : "▼") : ""}
              </th>
              <th className="disk-sort-th" style={{ textAlign: "right" }} onClick={() => toggleSort("modified")}>{studioText("Modified ")}{sortBy === "modified" ? (sortAsc ? "▲" : "▼") : ""}
              </th>
              <th style={{ textAlign: "right" }}>{studioText("Actions")}</th>
            </tr>
          </thead>
          <VirtualTableBody
            scrollRef={listingScrollRef}
            count={entries.length}
            columns={scope === "workspace" ? 5 : 4}
            resetKey={JSON.stringify([scope, currentDir, filter, showHidden, sortBy, sortAsc])}
            enabled={!renamingPath}
            renderRow={(index) => {
              const item = entries[index];
              const isChecked = selected.includes(item.rel_path);
              const isRenaming = renamingPath === item.rel_path;
              return (
                <tr key={item.rel_path} className="virtual-table-row" aria-rowindex={index + 2}>
                  {scope === "workspace" && (
                    <td style={{ textAlign: "center" }}>
                      {!item.is_secret && (
                        <input
                          type="checkbox"
                          data-path={item.rel_path}
                          checked={isChecked}
                          onChange={(e) => {
                            const checked = e.target.checked;
                            setSelected((prev) =>
                              checked ? [...prev, item.rel_path] : prev.filter((p) => p !== item.rel_path)
                            );
                          }}
                        />
                      )}
                    </td>
                  )}
                  <td
                    style={{ cursor: item.is_dir && !isRenaming ? "pointer" : "default", maxWidth: 260, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                    onClick={() => !isRenaming && item.is_dir && loadDir(item.rel_path)}
                    title={item.rel_path}
                  >
                    {isRenaming ? (
                      <span style={{ display: "inline-flex", gap: 4, alignItems: "center" }} onClick={(e) => e.stopPropagation()}>
                        <input
                          autoFocus
                          id="input-disk-rename"
                          value={renameValue}
                          onChange={(e) => setRenameValue(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") submitRename(item.rel_path);
                            if (e.key === "Escape") setRenamingPath(null);
                          }}
                          style={{ padding: "2px 5px", fontSize: 11, width: 150 }}
                        />
                        <button id="btn-disk-rename-save" className="btn btn-ok btn-sm" onClick={() => submitRename(item.rel_path)}>{studioText("Save")}</button>
                        <button className="btn btn-sec btn-sm" onClick={() => setRenamingPath(null)}>&times;</button>
                      </span>
                    ) : (
                      (() => {
                        const b = entryBadge(item);
                        return (
                          <>
                            <span className={`disk-kind-tag ${b.cls}`}>{b.label}</span>
                            <span>{item.name}</span>
                          </>
                        );
                      })()
                    )}
                  </td>
                  <td className="muted" style={{ fontSize: 10, whiteSpace: "nowrap", textAlign: "right" }}>
                    {item.is_dir ? studioText("dir") : fmtSize(item.size_bytes)}
                  </td>
                  <td className="muted" style={{ fontSize: 10, whiteSpace: "nowrap", textAlign: "right" }}>
                    {item.modified_utc || "-"}
                  </td>
                  <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                    {item.is_secret ? (
                      <span className="badge b-bad">{studioText("LOCKED")}</span>
                    ) : (
                      <>
                        {item.kind === "csv_bars" && scope === "workspace" && (
                          <button
                            className="btn btn-ok btn-sm"
                            style={{ marginRight: 3 }}
                            onClick={() => onLoadCsvToChart(item.rel_path, item.name.replace(/\.csv$/i, ""))}
                          >{studioText("Chart")}</button>
                        )}
                        {item.kind === "checkpoint" && onAttachCheckpoint && scope === "workspace" && (
                          <button
                            className="btn btn-sm"
                            style={{ marginRight: 3 }}
                            onClick={() => onAttachCheckpoint(item.rel_path)}
                          >{studioText("AI")}</button>
                        )}
                        {item.kind === "text" && (
                          <button
                            className="btn btn-sec btn-sm"
                            style={{ marginRight: 3 }}
                            onClick={() => openFile(item.rel_path)}
                          >
                            {scope === "workspace" ? studioText("Edit") : studioText("View")}
                          </button>
                        )}
                        {scope === "workspace" && !isRenaming && (
                          <button
                            className="btn btn-sec btn-sm"
                            style={{ marginRight: 3 }}
                            data-rename-path={item.rel_path}
                            onClick={() => {
                              setRenamingPath(item.rel_path);
                              setRenameValue(item.name);
                            }}
                          >{studioText("Ren")}</button>
                        )}
                        {!item.is_dir && (
                          <button className="btn btn-sec btn-sm" onClick={() => downloadFile(item.rel_path)} title={studioText("Download to computer")}>{studioText("DL")}</button>
                        )}
                      </>
                    )}
                  </td>
                </tr>
              );
            }}
          />
        </table>
      </div>

      {editorPath !== null && (
        <div className="disk-editor-box" id="disk-file-editor">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, marginBottom: 4 }}>
            <b style={{ fontSize: 11.5 }}>{editorPath} {editorReadOnly && <span className="badge b-warn">{studioText("READ-ONLY")}</span>}</b>
            <div style={{ display: "flex", gap: 4 }}>
              {!editorReadOnly && (
                <button className="btn btn-ok btn-sm" id="btn-save-disk-file" onClick={saveFile} disabled={saving}>
                  {saving ? studioText("Saving...") : studioText("Save")}
                </button>
              )}
              <button className="btn btn-sec btn-sm" onClick={() => setEditorPath(null)}>&times;</button>
            </div>
          </div>
          <textarea
            className="script-ed-area"
            style={{ minHeight: 150, maxHeight: 280, border: "1px solid var(--border)", borderRadius: 6 }}
            value={editorText}
            readOnly={editorReadOnly}
            spellCheck={false}
            onChange={(e) => setEditorText(e.target.value)}
            onKeyDown={(ev) => {
              if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "s") {
                ev.preventDefault();
                saveFile();
              } else if (ev.key === "Tab") {
                ev.preventDefault();
                const el = ev.currentTarget;
                const s = el.selectionStart;
                const e = el.selectionEnd;
                setEditorText(editorText.slice(0, s) + "  " + editorText.slice(e));
                requestAnimationFrame(() => {
                  el.selectionStart = s + 2;
                  el.selectionEnd = s + 2;
                });
              }
            }}
          />
        </div>
      )}
    </div>
  );
};
