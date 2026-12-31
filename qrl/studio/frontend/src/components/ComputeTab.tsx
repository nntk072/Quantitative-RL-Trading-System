import { studioText } from "../i18n";
import React, { useEffect, useMemo, useState } from "react";
import { apiGet, apiPost } from "../api";

interface Props {
  onApplyToTrain?: (patch: { device: string; n_envs: number; batch_size: number }) => void;
  onToast?: (msg: string, level?: string) => void;
}

export const ComputeTab: React.FC<Props> = ({ onApplyToTrain, onToast }) => {
  const [hw, setHw] = useState<any>(null);
  const [inv, setInv] = useState<any>(null);
  const [slurmJobs, setSlurmJobs] = useState<any[]>([]);
  const [partQuery, setPartQuery] = useState("");
  const [gpuOnly, setGpuOnly] = useState(true);
  const [idleOnly, setIdleOnly] = useState(false);
  const [sshHost, setSshHost] = useState(() => {
    try {
      return localStorage.getItem("qrl_studio_ssh_host") || "user@login.cluster.edu";
    } catch {
      return "user@login.cluster.edu";
    }
  });
  const [remoteRepo, setRemoteRepo] = useState(() => {
    try {
      return localStorage.getItem("qrl_studio_remote_repo") || "~/Quantitative-RL-Trading-System";
    } catch {
      return "~/Quantitative-RL-Trading-System";
    }
  });
  const [sbatchName, setSbatchName] = useState("qrl-train");
  const [sbatchPart, setSbatchPart] = useState("gpu-h200-141g-short");
  const [sbatchGpus, setSbatchGpus] = useState(1);
  const [sbatchCpus, setSbatchCpus] = useState(8);
  const [sbatchMem, setSbatchMem] = useState(32);
  const [sbatchTime, setSbatchTime] = useState("04:00:00");
  const [sbatchCmd, setSbatchCmd] = useState("qrl-study validate");
  const [sbatchOut, setSbatchOut] = useState("Script preview will appear here (never auto-submitted).");

  const refresh = async () => {
    const [r, s, j] = await Promise.all([
      apiGet("/api/compute/resources").catch(() => null),
      apiGet("/api/compute/slurm/inventory").catch(() => null),
      apiGet("/api/compute/slurm/jobs").catch(() => null),
    ]);
    if (r) setHw(r);
    if (s) setInv(s);
    if (j) setSlurmJobs(j.jobs || []);
  };

  useEffect(() => {
    refresh();
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem("qrl_studio_ssh_host", sshHost);
      localStorage.setItem("qrl_studio_remote_repo", remoteRepo);
    } catch {
      // ignore storage errors
    }
  }, [sshHost, remoteRepo]);

  const genScript = async () => {
    const res = await apiPost("/api/compute/slurm/script", {
      job_name: sbatchName,
      partition: sbatchPart,
      gpus: sbatchGpus,
      cpus: sbatchCpus,
      mem_gb: sbatchMem,
      time_limit: sbatchTime,
      command: sbatchCmd,
    });
    setSbatchOut(res.script || "Failed to generate script.");
  };

  const filteredPartitions = useMemo(() => {
    const rows: any[] = inv?.partitions || [];
    const q = partQuery.trim().toLowerCase();
    return rows
      .filter((p) => {
        const gres = String(p.gres || "").toLowerCase();
        const isGpu = gres.includes("gpu") || String(p.partition || "").toLowerCase().includes("gpu");
        if (gpuOnly && !isGpu) return false;
        if (idleOnly && !String(p.state || "").toLowerCase().includes("idle") && !String(p.state || "").toLowerCase().includes("mix")) {
          return false;
        }
        if (q && !`${p.partition} ${p.gres} ${p.state}`.toLowerCase().includes(q)) return false;
        return true;
      })
      .sort((a, b) => {
        const aGpu = String(a.gres || "").toLowerCase().includes("gpu") || String(a.partition || "").toLowerCase().includes("gpu") ? 0 : 1;
        const bGpu = String(b.gres || "").toLowerCase().includes("gpu") || String(b.partition || "").toLowerCase().includes("gpu") ? 0 : 1;
        return aGpu - bGpu || String(a.partition).localeCompare(String(b.partition));
      });
  }, [inv, partQuery, gpuOnly, idleOnly]);

  const ramPct = hw?.ram_total_gb ? Math.round((hw.ram_used_gb / hw.ram_total_gb) * 100) : 0;
  const diskPct = hw?.disk_total_gb ? Math.round((hw.disk_used_gb / hw.disk_total_gb) * 100) : 0;
  const sshTunnelCmd = `ssh -N -L 8080:127.0.0.1:8080 ${sshHost}`;
  const rsyncCmd = `rsync -avz data/ ${sshHost}:${remoteRepo}/data/`;

  return (
    <div id="compute-tab">
      {hw && (
        <div className="kpi-strip">
          <div className="kpi-box"><div className="lbl">{studioText("Host")}</div><div className="val neu" style={{ fontSize: 13 }}>{hw.hostname}</div></div>
          <div className="kpi-box"><div className="lbl">{studioText("CPU Cores")}</div><div className="val neu">{hw.cpu_count}</div></div>
          <div className="kpi-box"><div className="lbl">{studioText("RAM Free")}</div><div className="val pos">{hw.ram_available_gb}{studioText(" GB")}</div></div>
          <div className="kpi-box"><div className="lbl">{studioText("Disk Free")}</div><div className="val pos">{hw.disk_free_gb}{studioText(" GB")}</div></div>
          <div className="kpi-box"><div className="lbl">{studioText("GPU")}</div><div className="val neu" style={{ fontSize: 13 }}>{hw.gpu?.cuda_available ? hw.gpu.device_name : studioText("CPU Only")}</div></div>
          <div className="kpi-box"><div className="lbl">{studioText("Native Engine")}</div><div className="val pos">{hw.qrl_native_available ? studioText("Rust OK") : studioText("Python")}</div></div>
        </div>
      )}

      <div className="split-2">
        <div className="card">
          <h3>
            <span>{studioText("Local Capacity & Auto-Tuning")}</span>
            <button className="btn btn-sec btn-sm" onClick={refresh}>{studioText("Re-scan")}</button>
          </h3>
          {hw && (
            <>
              <div className="muted">{studioText("RAM: ")}{hw.ram_used_gb} / {hw.ram_total_gb}{studioText(" GB (")}{ramPct}%)</div>
              <div className="bar-track" style={{ marginBottom: 10 }}>
                <div className={`bar-fill ${ramPct > 85 ? "bar-fill-warn" : ""}`} style={{ width: `${ramPct}%` }} />
              </div>
              <div className="muted">{studioText("Disk: ")}{hw.disk_used_gb} / {hw.disk_total_gb}{studioText(" GB (")}{diskPct}%)</div>
              <div className="bar-track" style={{ marginBottom: 10 }}>
                <div className={`bar-fill ${diskPct > 90 ? "bar-fill-warn" : ""}`} style={{ width: `${diskPct}%` }} />
              </div>
              <div className="banner banner-ok" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <span>{studioText("Recommended: ")}<b>{studioText("device=")}{hw.recommendations.recommended_device}</b>,{" "}
                  <b>{studioText("n_envs=")}{hw.recommendations.recommended_n_envs}</b>,{" "}
                  <b>{studioText("batch_size=")}{hw.recommendations.recommended_batch_size}</b>
                </span>
                {onApplyToTrain && (
                  <button
                    className="btn btn-ok btn-sm"
                    id="btn-apply-hw-train"
                    onClick={() =>
                      onApplyToTrain({
                        device: hw.recommendations.recommended_device,
                        n_envs: hw.recommendations.recommended_n_envs,
                        batch_size: hw.recommendations.recommended_batch_size,
                      })
                    }
                  >{studioText("Apply → Train Tab")}</button>
                )}
              </div>
            </>
          )}
        </div>

        <div className="card">
          <h3>
            <span>{studioText("Multi-Machine SSH / Rsync Profile")}</span>
            <span className="badge b-info">{slurmJobs.length}{studioText(" active")}</span>
          </h3>
          <div className="form-grid" style={{ marginBottom: 6 }}>
            <div className="field">
              <label>{studioText("SSH Host (user@host)")}</label>
              <input value={sshHost} onChange={(e) => setSshHost(e.target.value)} />
            </div>
            <div className="field">
              <label>{studioText("Remote Repo Path")}</label>
              <input value={remoteRepo} onChange={(e) => setRemoteRepo(e.target.value)} />
            </div>
          </div>
          <div className="cmd-copy">
            <span>{sshTunnelCmd}</span>
            <button
              className="btn btn-sec btn-sm"
              onClick={() => {
                navigator.clipboard?.writeText(sshTunnelCmd);
                onToast?.(studioText("Copied SSH tunnel command"), "ok");
              }}
            >{studioText("Copy")}</button>
          </div>
          <div className="cmd-copy">
            <span>{rsyncCmd}</span>
            <button
              className="btn btn-sec btn-sm"
              onClick={() => {
                navigator.clipboard?.writeText(rsyncCmd);
                onToast?.(studioText("Copied rsync command"), "ok");
              }}
            >{studioText("Copy")}</button>
          </div>
        </div>
      </div>

      <div className="card">
        <h3>
          <span>{studioText("My Active Slurm Jobs (Read-Only squeue --me)")}</span>
          <button className="btn btn-sec btn-sm" onClick={refresh}>{studioText("Refresh Jobs")}</button>
        </h3>
        <div className="scroll-box" style={{ maxHeight: 150 }}>
          <table className="grid">
            <thead>
              <tr><th>{studioText("Job ID")}</th><th>{studioText("Name")}</th><th>{studioText("Partition")}</th><th>{studioText("State")}</th><th>{studioText("Elapsed")}</th><th>{studioText("Limit")}</th><th>{studioText("Node")}</th></tr>
            </thead>
            <tbody>
              {slurmJobs.length ? (
                slurmJobs.map((j) => (
                  <tr key={j.job_id}>
                    <td>{j.job_id}</td>
                    <td>{j.name}</td>
                    <td>{j.partition}</td>
                    <td><span className={`badge ${j.state === "RUNNING" ? "b-ok" : "b-warn"}`}>{j.state}</span></td>
                    <td>{j.elapsed}</td>
                    <td>{j.time_limit}</td>
                    <td>{j.node || "—"}</td>
                  </tr>
                ))
              ) : (
                <tr><td colSpan={7} className="muted">{studioText("No active Slurm jobs reported for this user (or squeue unavailable).")}</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <div className="split-2">
        <div className="card">
          <h3>
            <span>{studioText("Slurm Partition Inventory (GPU-First)")}</span>
            <span className="badge b-info">{filteredPartitions.length} / {inv?.partitions?.length || 0}</span>
          </h3>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center", marginBottom: 6 }}>
            <input
              placeholder={studioText("Filter (h200, a100, v100...)")}
              value={partQuery}
              onChange={(e) => setPartQuery(e.target.value)}
              style={{ flex: 1, minWidth: 120, padding: "3px 6px" }}
            />
            <label style={{ display: "inline-flex", gap: 4, alignItems: "center", fontSize: 11 }}>
              <input type="checkbox" checked={gpuOnly} onChange={(e) => setGpuOnly(e.target.checked)} />{studioText("GPU Only")}</label>
            <label style={{ display: "inline-flex", gap: 4, alignItems: "center", fontSize: 11 }}>
              <input type="checkbox" checked={idleOnly} onChange={(e) => setIdleOnly(e.target.checked)} />{studioText("Idle/Mix")}</label>
          </div>
          <div className="scroll-box" style={{ maxHeight: 230 }}>
            <table className="grid">
              <thead>
                <tr><th>{studioText("Partition")}</th><th>{studioText("Avail")}</th><th>{studioText("Limit")}</th><th>{studioText("Nodes")}</th><th>{studioText("State")}</th><th>{studioText("GRES")}</th></tr>
              </thead>
              <tbody>
                {filteredPartitions.map((p: any, i: number) => (
                  <tr key={i} style={{ cursor: "pointer" }} onClick={() => setSbatchPart(p.partition)}>
                    <td>{p.partition}</td>
                    <td>{p.avail}</td>
                    <td>{p.timelimit}</td>
                    <td>{p.nodes}</td>
                    <td>{p.state}</td>
                    <td>{p.gres}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3>
            <span>{studioText("Safe Slurm Batch Script Generator")}</span>
            <span className="badge b-ok">{studioText("Preview Only")}</span>
          </h3>
          <div className="form-grid">
            <div className="field"><label>{studioText("Job Name")}</label><input value={sbatchName} onChange={(e) => setSbatchName(e.target.value)} /></div>
            <div className="field"><label>{studioText("Partition")}</label><input value={sbatchPart} onChange={(e) => setSbatchPart(e.target.value)} /></div>
            <div className="field"><label>{studioText("GPUs")}</label><input type="number" value={sbatchGpus} onChange={(e) => setSbatchGpus(Number(e.target.value))} /></div>
            <div className="field"><label>{studioText("CPUs")}</label><input type="number" value={sbatchCpus} onChange={(e) => setSbatchCpus(Number(e.target.value))} /></div>
            <div className="field"><label>{studioText("Memory (GB)")}</label><input type="number" value={sbatchMem} onChange={(e) => setSbatchMem(Number(e.target.value))} /></div>
            <div className="field"><label>{studioText("Walltime")}</label><input value={sbatchTime} onChange={(e) => setSbatchTime(e.target.value)} /></div>
          </div>
          <div className="field" style={{ marginTop: 7 }}><label>{studioText("Command")}</label><input value={sbatchCmd} onChange={(e) => setSbatchCmd(e.target.value)} /></div>
          <div style={{ display: "flex", gap: 6, marginTop: 7 }}>
            <button className="btn" onClick={genScript}>{studioText("Generate sbatch Script")}</button>
            <button
              className="btn btn-sec btn-sm"
              disabled={!sbatchOut || sbatchOut.startsWith("Script preview")}
              onClick={() => {
                navigator.clipboard?.writeText(sbatchOut);
                onToast?.(studioText("Copied sbatch script to clipboard"), "ok");
              }}
            >{studioText("Copy Script")}</button>
          </div>
          <pre className="log-box" style={{ marginTop: 7 }}>{sbatchOut}</pre>
        </div>
      </div>
    </div>
  );
};
