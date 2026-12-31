import { studioText, type StudioMessage } from "../i18n";
import { useDraftState, canPoll, hasDraft } from "../workspace";
import React, { useEffect, useRef, useState } from "react";
import { apiGet, apiPost } from "../api";

export interface TrainDraftPatch {
  algorithm?: string;
  device?: string;
  n_envs?: number;
  batch_size?: number;
  checkpoint_path?: string;
  variant?: string;
  learning_rate?: number;
  promoted_features?: string[];
  nonce: number;
}

interface Props {
  workspaceAccount: string;
  visible: boolean;
  promotedFeatures: string[];
  draftPatch?: TrainDraftPatch | null;
  onClearDraftPatch?: () => void;
  onLoadCheckpointToCopilot: (path: string) => void;
  onToast: (msg: string, level?: string) => void;
}

const CURVE_COLORS = ["#22c55e", "#3b82f6", "#f59e0b", "#ec4899", "#a855f7"];

const MiniLineChart: React.FC<{
  series: { label: string; color: string; values: number[] }[];
  height?: number;
  emptyText?: string;
}> = ({ series, height = 120, emptyText = "No curve points yet." }) => {
  const valid = series.filter((s) => s.values.length >= 2);
  if (!valid.length) {
    return (
      <div className="muted" style={{ padding: "12px 0", fontSize: 11.5 }}>
        {emptyText}
      </div>
    );
  }
  const allVals = valid.flatMap((s) => s.values);
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const span = maxV - minV || 1;
  const w = 420;
  const pad = 10;

  return (
    <div style={{ width: "100%", overflow: "hidden" }}>
      <svg viewBox={`0 0 ${w} ${height}`} style={{ width: "100%", height, display: "block" }}>
        <line x1={pad} y1={pad} x2={w - pad} y2={pad} stroke="var(--border)" strokeDasharray="3 3" />
        <line
          x1={pad}
          y1={height - pad}
          x2={w - pad}
          y2={height - pad}
          stroke="var(--border)"
          strokeDasharray="3 3"
        />
        {valid.map((s) => {
          const pts = s.values
            .map((v, idx) => {
              const x = pad + (idx / Math.max(1, s.values.length - 1)) * (w - pad * 2);
              const y = height - pad - ((v - minV) / span) * (height - pad * 2);
              return `${x.toFixed(1)},${y.toFixed(1)}`;
            })
            .join(" ");
          return (
            <polyline
              key={s.label}
              fill="none"
              stroke={s.color}
              strokeWidth={1.8}
              points={pts}
            />
          );
        })}
        <text x={pad + 2} y={pad + 9} fill="var(--muted)" fontSize="9">
          {maxV.toFixed(4)}
        </text>
        <text x={pad + 2} y={height - pad - 3} fill="var(--muted)" fontSize="9">
          {minV.toFixed(4)}
        </text>
      </svg>
      <div style={{ display: "flex", gap: 10, flexWrap: "wrap", fontSize: 10.5, marginTop: 2 }}>
        {valid.map((s) => (
          <span key={s.label} style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span
              style={{
                width: 8,
                height: 8,
                borderRadius: 2,
                background: s.color,
                display: "inline-block",
              }}
            />
            <span className="muted">{s.label}</span>
          </span>
        ))}
      </div>
    </div>
  );
};

export const TrainTab: React.FC<Props> = ({
  workspaceAccount,
  visible,
  promotedFeatures,
  draftPatch,
  onClearDraftPatch,
  onLoadCheckpointToCopilot,
  onToast,
}) => {
  const [restoredDraft] = useState(() => hasDraft(workspaceAccount, "seeds"));
  const editedBeforeDefaults = useRef(false);
  const [defaultsSkipped, setDefaultsSkipped] = useState(false);
  const [schema, setSchema] = useState<any>(null);
  const [formSection, setFormSection] = useDraftState<"core" | "finetune" | "hyper">(workspaceAccount, "formSection", "core");

  // Core config
  const [variant, setVariant] = useDraftState(workspaceAccount, "variant", "default");
  const [studyId, setStudyId] = useDraftState(workspaceAccount, "studyId", "");
  const [studies, setStudies] = useState<string[]>([]);
  const [registeredActions, setRegisteredActions] = useState<any[]>([]);
  const [registeredIndex, setRegisteredIndex] = useState("");
  const [registeredPreview, setRegisteredPreview] = useState<any>(null);
  const [registeredRequestId, setRegisteredRequestId] = useState("");
  const [algo, setAlgo] = useDraftState(workspaceAccount, "algo", "ppo");
  const [arch, setArch] = useDraftState(workspaceAccount, "arch", "");
  const [symbol, setSymbol] = useDraftState(workspaceAccount, "symbol", "US100.cash");
  const [steps, setSteps] = useDraftState(workspaceAccount, "steps", 100000);
  const [batch, setBatch] = useDraftState(workspaceAccount, "batch", 128);
  const [seed, setSeed] = useDraftState(workspaceAccount, "seed", 42);
  const [seeds, setSeeds] = useDraftState(workspaceAccount, "seeds", "42");
  const [nEnvs, setNEnvs] = useDraftState(workspaceAccount, "nEnvs", 1);
  const [device, setDevice] = useDraftState(workspaceAccount, "device", "auto");
  const [walkForward, setWalkForward] = useDraftState(workspaceAccount, "walkForward", false);
  const [wfSplits, setWfSplits] = useDraftState(workspaceAccount, "wfSplits", 5);

  // Fine-tuning config
  const [fineTuneMode, setFineTuneMode] = useDraftState<"scratch" | "warm_start" | "resume">(workspaceAccount, "fineTuneMode", "scratch");
  const [ckpt, setCkpt] = useDraftState(workspaceAccount, "ckpt", "");
  const [freezeEncoder, setFreezeEncoder] = useDraftState(workspaceAccount, "freezeEncoder", false);
  const [lrSchedule, setLrSchedule] = useDraftState(workspaceAccount, "lrSchedule", "constant");
  const [lrMultiplier, setLrMultiplier] = useDraftState(workspaceAccount, "lrMultiplier", 0.5);
  const [targetKl, setTargetKl] = useDraftState(workspaceAccount, "targetKl", 0.0);
  const [maxGradNorm, setMaxGradNorm] = useDraftState(workspaceAccount, "maxGradNorm", 0.5);

  // Hyperparams, reward & risk
  const [lr, setLr] = useDraftState(workspaceAccount, "lr", 0.0003);
  const [gamma, setGamma] = useDraftState(workspaceAccount, "gamma", 0.99);
  const [gaeLambda, setGaeLambda] = useDraftState(workspaceAccount, "gaeLambda", 0.95);
  const [clipRange, setClipRange] = useDraftState(workspaceAccount, "clipRange", 0.2);
  const [entCoef, setEntCoef] = useDraftState(workspaceAccount, "entCoef", 0.01);
  const [nSteps, setNSteps] = useDraftState(workspaceAccount, "nSteps", 2048);
  const [nEpochs, setNEpochs] = useDraftState(workspaceAccount, "nEpochs", 10);
  const [rewardType, setRewardType] = useDraftState(workspaceAccount, "rewardType", "equity_log_growth");
  const [dllUsd, setDllUsd] = useDraftState(workspaceAccount, "dllUsd", 1000);
  const [maxDdUsd, setMaxDdUsd] = useDraftState(workspaceAccount, "maxDdUsd", 2000);
  const [maxPos, setMaxPos] = useDraftState(workspaceAccount, "maxPos", 5);
  const [selectedFeatures, setSelectedFeatures] = useDraftState<string[]>(workspaceAccount, "selectedFeatures", []);

  // Preview / status
  const [trainMsg, setTrainMsg] = useState<StudioMessage>({ key: "Draft only. Training admission is unavailable." });
  const [previewOut, setPreviewOut] = useState<any>(null);

  // HPO state
  const [hpoTrials, setHpoTrials] = useDraftState(workspaceAccount, "hpoTrials", 12);
  const [tuneLr, setTuneLr] = useDraftState(workspaceAccount, "tuneLr", true);
  const [lrLow, setLrLow] = useDraftState(workspaceAccount, "lrLow", 0.00005);
  const [lrHigh, setLrHigh] = useDraftState(workspaceAccount, "lrHigh", 0.003);
  const [tuneGamma, setTuneGamma] = useDraftState(workspaceAccount, "tuneGamma", true);
  const [gammaLow, setGammaLow] = useDraftState(workspaceAccount, "gammaLow", 0.95);
  const [gammaHigh, setGammaHigh] = useDraftState(workspaceAccount, "gammaHigh", 0.999);
  const [tuneClip, setTuneClip] = useDraftState(workspaceAccount, "tuneClip", false);
  const [clipLow, setClipLow] = useDraftState(workspaceAccount, "clipLow", 0.1);
  const [clipHigh, setClipHigh] = useDraftState(workspaceAccount, "clipHigh", 0.3);
  const [tuneBatch, setTuneBatch] = useDraftState(workspaceAccount, "tuneBatch", false);
  const [hpoOut, setHpoOut] = useState<any>(null);
  const [planOut, setPlanOut] = useState<any>(null);
  const planRequest = useRef(0);
  const [planConfig, setPlanConfig] = useDraftState(workspaceAccount, "planConfig", "config/base/default.yaml");
  const [planFolds, setPlanFolds] = useDraftState(workspaceAccount, "planFolds", 0);
  const [planPurge, setPlanPurge] = useDraftState(workspaceAccount, "planPurge", 60);
  const [planEmbargo, setPlanEmbargo] = useDraftState(workspaceAccount, "planEmbargo", 20);
  const [planHorizon, setPlanHorizon] = useDraftState(workspaceAccount, "planHorizon", 0);
  const [planFoldSteps, setPlanFoldSteps] = useDraftState(workspaceAccount, "planFoldSteps", 0);
  useEffect(() => {
    planRequest.current += 1;
    setPlanOut(null);
    return () => { planRequest.current += 1; };
  }, [studyId, algo, seeds, planConfig, planFolds, planPurge, planEmbargo, planHorizon, planFoldSteps]);
  const resolvePlan = async () => {
    const request = ++planRequest.current;
    try {
      const seedValues = seeds.split(",").map(x => x.trim());
      if (seedValues.some(x => !/^\d+$/.test(x) || Number(x) >= 2 ** 32) || !Number.isInteger(planFolds) || planFolds < 0 || planFolds > 20)
        throw new Error("Enter valid seeds and a fold count from 0 to 20.");
      const result = await apiPost("/api/train/plan", {
        study_id: studyId, algorithm: algo, config: planConfig,
        seeds: seedValues.map(Number), folds: Array.from({ length: planFolds }, (_, i) => i),
        ...(planFolds ? { purge_bars: planPurge, embargo_bars: planEmbargo,
          label_horizon_bars: planHorizon, ...(planFoldSteps ? { fold_steps: planFoldSteps } : {}) } : {}),
      });
      if (request === planRequest.current) setPlanOut(result);
    } catch (e: any) { if (request === planRequest.current) onToast(e.message, "warn"); }
  };
  const [hpoStudy, setHpoStudy] = useDraftState(workspaceAccount, "hpoStudy", "");

  // Runs & jobs
  const [refreshError, setRefreshError] = useState(false);
  const [runs, setRuns] = useState<any[]>([]);
  const [selectedRuns, setSelectedRuns] = useState<string[]>([]);
  const [compareOut, setCompareOut] = useState<any>(null);
  const [jobs, setJobs] = useState<any[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeJobMeta, setActiveJobMeta] = useState<any>(null);
  const [jobLog, setJobLog] = useState("Select a job to inspect logs.");
  const [jobMetrics, setJobMetrics] = useState<any[]>([]);
  const [jobDiagnostics, setJobDiagnostics] = useState<any[]>([]);

  const refresh = async () => {
    try {
      const [rData, jData] = await Promise.all([apiGet("/api/runs"), apiGet("/api/jobs")]);
      setRefreshError(false);
      setRuns(rData.runs || []);
      setJobs(jData.jobs || []);
    } catch {
      setRefreshError(true);
    }
  };

  useEffect(() => {
    apiGet("/api/actions/registry")
      .then((catalog: any) => setRegisteredActions(catalog.actions || []))
      .catch(() => setRegisteredActions([]));
    apiGet("/api/governance/studies?page_size=100")
      .then((catalog: any) => setStudies((catalog.items || []).filter((s: any) => s.type === "empirical").map((s: any) => s.id)))
      .catch(() => setStudies([]));
    apiGet("/api/config/schema")
      .then((s) => {
        setSchema(s);
        if (restoredDraft) return;
        if (editedBeforeDefaults.current) {
          setDefaultsSkipped(true);
          return;
        }
        if (s.primary_symbol) setSymbol(s.primary_symbol);
        if (s.defaults?.algorithm) setAlgo(s.defaults.algorithm);
        if (s.defaults?.total_timesteps) setSteps(s.defaults.total_timesteps);
        if (s.defaults?.learning_rate) setLr(s.defaults.learning_rate);
        if (s.defaults?.seed) {
          setSeed(s.defaults.seed);
          setSeeds(String(s.defaults.seed));
        }
        if (s.defaults?.n_envs) setNEnvs(s.defaults.n_envs);
        if (s.defaults?.device) setDevice(s.defaults.device);
        if (s.ppo) {
          setGamma(s.ppo.gamma ?? 0.99);
          setGaeLambda(s.ppo.gae_lambda ?? 0.95);
          setClipRange(s.ppo.clip_range ?? 0.2);
          setEntCoef(s.ppo.ent_coef ?? 0.01);
          setNSteps(s.ppo.n_steps ?? 2048);
          setNEpochs(s.ppo.n_epochs ?? 10);
          setMaxGradNorm(s.ppo.max_grad_norm ?? 0.5);
          setBatch(s.ppo.batch_size ?? 128);
        }
        if (s.reward?.type) setRewardType(s.reward.type);
        if (s.risk) {
          setDllUsd(s.risk.daily_loss_limit_usd ?? 0);
          setMaxDdUsd(s.risk.max_drawdown_usd ?? 0);
          setMaxPos(s.risk.max_position_size ?? 0);
        }
      })
      .catch(() => {});
    refresh();
  }, []);

  useEffect(() => {
    setSelectedFeatures((prev) => (prev.length ? prev : promotedFeatures));
  }, [promotedFeatures]);

  useEffect(() => {
    if (!draftPatch) return;
    if (draftPatch.algorithm) setAlgo(draftPatch.algorithm);
    if (draftPatch.device) setDevice(draftPatch.device);
    if (draftPatch.n_envs) setNEnvs(draftPatch.n_envs);
    if (draftPatch.batch_size) setBatch(draftPatch.batch_size);
    if (draftPatch.variant) setVariant(draftPatch.variant);
    if (draftPatch.learning_rate) setLr(draftPatch.learning_rate);
    if (draftPatch.checkpoint_path) {
      setCkpt(draftPatch.checkpoint_path);
      setFineTuneMode("warm_start");
      setFormSection("finetune");
    }
    if (draftPatch.promoted_features?.length) {
      setSelectedFeatures(draftPatch.promoted_features);
    }
    onToast(studioText("Draft updated. Checkpoint and feature binding remain unavailable."), "info");
    onClearDraftPatch?.();
  }, [draftPatch?.nonce]);

  // Auto-poll active job every 2s while running/queued
  useEffect(() => {
    if (!activeJobId || !visible) return;
    const isActive =
      !activeJobMeta || activeJobMeta.status === "running" || activeJobMeta.status === "queued";
    if (!isActive) return;
    const id = window.setInterval(async () => {
      if (!canPoll(visible, !document.hidden)) return;
      try {
        const [j, m, d] = await Promise.all([
          apiGet(`/api/jobs/${activeJobId}`),
          apiGet(`/api/jobs/${activeJobId}/metrics`),
          apiGet(`/api/jobs/${activeJobId}/diagnostics`),
        ]);
        setActiveJobMeta(j);
        setJobLog((j.log_lines || []).join("\n") || "(waiting for output...)");
        setJobMetrics(m.points || []);
        setJobDiagnostics(d.runs || []);
        if (j.status !== "running" && j.status !== "queued") {
          refresh();
        }
      } catch {
        // ignore transient poll error
      }
    }, 2000);
    return () => window.clearInterval(id);
  }, [activeJobId, activeJobMeta?.status, visible]);

  const buildPayload = (dryRun: boolean) => ({
    study_id: studyId,
    variant,
    algorithm: algo,
    arch,
    symbol,
    timesteps: steps,
    learning_rate: lr,
    batch_size: batch,
    seed,
    seeds: seeds.trim() || String(seed),
    n_envs: nEnvs,
    device,
    walk_forward: false,
    wf_splits: wfSplits,
    fine_tune_mode: "scratch",
    target_kl: algo === "ppo" && targetKl > 0 ? targetKl : null,
    gamma,
    gae_lambda: algo === "ppo" ? gaeLambda : undefined,
    clip_range: algo === "ppo" ? clipRange : undefined,
    ent_coef: entCoef,
    n_steps: algo === "ppo" ? nSteps : undefined,
    n_epochs: algo === "ppo" ? nEpochs : undefined,
    period_role: "development_validation",
    dry_run: dryRun,
  });

  const previewCommand = async () => {
    setTrainMsg({ key: "Resolving configuration…" });
    setPreviewOut(null);
    try {
      const p = await apiPost("/api/train/preview", buildPayload(true));
      setPreviewOut(p);
      setTrainMsg({ key: p.can_submit ? "Admission verified for this draft." : "Command preview generated. Admission has not been checked." });
    } catch (err: any) {
      setPreviewOut(null);
      setTrainMsg({ key: "Preview error: {0}", values: [err.message] });
    }
  };

  const previewRegistered = async () => {
    const action = registeredActions[Number(registeredIndex)];
    if (registeredIndex === "" || !action) return;
    setRegisteredPreview(null);
    try {
      const preview = await apiPost("/api/actions/preview", action);
      setRegisteredPreview(preview);
      setRegisteredRequestId(crypto.randomUUID());
      setTrainMsg({ key: "Registered action verified. Review its study and revision before submission." });
    } catch (err: any) {
      setTrainMsg({ key: "Admission error: {0}", values: [err.message] });
    }
  };

  const submitRegistered = async () => {
    const action = registeredActions[Number(registeredIndex)];
    if (registeredIndex === "" || !action || !registeredPreview?.preview_id ||
      action.action !== registeredPreview.action || action.study_id !== registeredPreview.study_id ||
      action.revision !== registeredPreview.revision) return;
    try {
      const job = await apiPost("/api/actions/submit", {
        ...action, preview_id: registeredPreview.preview_id, request_id: registeredRequestId,
      });
      setTrainMsg({ key: "Job accepted: {0}", values: [job.job_id] });
      setRegisteredPreview(null);
      await viewJob(job.job_id);
    } catch (err: any) {
      setTrainMsg({ key: "Submission error: {0}. Retry uses the same request ID.", values: [err.message] });
    }
  };

  const selectedAction = registeredIndex === "" ? null : registeredActions[Number(registeredIndex)];
  const registeredVerified = Boolean(selectedAction && registeredPreview?.preview_id &&
    selectedAction.action === registeredPreview.action && selectedAction.study_id === registeredPreview.study_id &&
    selectedAction.revision === registeredPreview.revision);

  const runHpo = async () => {
    const param_space: any[] = [];
    if (tuneLr) param_space.push({ name: "learning_rate", kind: "float", low: lrLow, high: lrHigh, log: true });
    if (tuneGamma) param_space.push({ name: "gamma", kind: "float", low: gammaLow, high: gammaHigh, log: false });
    if (tuneClip) param_space.push({ name: "clip_range", kind: "float", low: clipLow, high: clipHigh, log: false });
    if (tuneBatch) param_space.push({ name: "batch_size", kind: "categorical", choices: [64, 128, 256, 512] });
    if (!param_space.length) {
      onToast(studioText("Enable at least one parameter to tune."), "warn");
      return;
    }
    try {
      const d = await apiPost("/api/hpo/run", {
        n_trials: hpoTrials,
        sampler: "random",
        objective: "synthetic_penalty",
        seed,
        period_role: "development_validation",
        param_space,
      });
      if (d.preview_only !== true || d.selection_allowed !== false) {
        throw new Error("Synthetic preview status unavailable.");
      }
      setHpoOut(d);
      onToast(studioText("Synthetic preview generated. Results cannot select training parameters."), "info");
    } catch (err: any) {
      setHpoOut(null);
      onToast(err.message, "warn");
    }
  };

  const compareRuns = async () => {
    if (!selectedRuns.length) return;
    try {
      const d = await apiGet(`/api/runs/compare?paths=${encodeURIComponent(selectedRuns.join(","))}`);
      setCompareOut(d);
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  const viewJob = async (id: string) => {
    setActiveJobId(id);
    setJobDiagnostics([]);
    const [j, m, d] = await Promise.all([apiGet(`/api/jobs/${id}`), apiGet(`/api/jobs/${id}/metrics`),
      apiGet(`/api/jobs/${id}/diagnostics`)]);
    setActiveJobMeta(j);
    setJobLog((j.log_lines || []).join("\n") || "(no output yet)");
    setJobMetrics(m.points || []);
    setJobDiagnostics(d.runs || []);
  };

  const cancelJob = async (id: string) => {
    try {
      await apiPost(`/api/jobs/${id}/cancel`, {});
      onToast(studioText("Cancellation sent for job {0}.", [id]), "info");
      refresh();
      viewJob(id);
    } catch (err: any) {
      onToast(err.message, "warn");
    }
  };

  return (
    <div className="split-train" id="train-studio-tab" onChangeCapture={() => { editedBeforeDefaults.current = true; }}>
      <div>
        <div className="card">
          <h3>
            <span>{studioText("Model Config & Fine-Tune Studio")}</span>
            <span className="badge b-info">{studioText("Research draft · admission unverified")}</span>
          </h3>
          {defaultsSkipped && <p role="status">{studioText("Your edits were preserved while configuration defaults loaded. Review the draft settings.")}</p>}
          <div className="field">
            <label htmlFor="registered-action">{studioText("Registered action")}</label>
            <select id="registered-action" value={registeredIndex} onChange={(e) => {
              setRegisteredIndex(e.target.value);
              setRegisteredPreview(null);
            }}>
              <option value="">{registeredActions.length ? studioText("Select an action") : studioText("No local actions registered")}</option>
              {registeredActions.map((a, index) => (
                <option key={index} value={index}>{a.action} · {a.study_id} · {a.revision}</option>
              ))}
            </select>
            <div style={{ display: "flex", gap: 6 }}>
              <button className="btn btn-sec btn-sm" disabled={registeredIndex === ""} onClick={previewRegistered}>{studioText("Verify action")}</button>
              <button className="btn btn-sm" disabled={!registeredVerified} onClick={submitRegistered}>{studioText("Submit verified action")}</button>
            </div>
            {registeredVerified && (
              <div className="muted" style={{ overflowWrap: "anywhere", fontSize: 11 }}>
                {registeredPreview.action} · {registeredPreview.study_id} · {registeredPreview.revision}
                {" · "}{registeredPreview.actual_period_role}
                <br />{studioText("Config ")}{registeredPreview.resolved_config_sha256}
                <div>{studioText("Execution summary")}</div>
                {registeredPreview.execution_summary?.resources && <div>
                  {studioText("Resource minimums")} · {registeredPreview.execution_summary.resources.mode}
                  {" · "}{registeredPreview.execution_summary.resources.minimum_cpus} {studioText("CPUs")}
                  {" · "}{(registeredPreview.execution_summary.resources.minimum_memory_bytes / 2 ** 30).toFixed(2)} {studioText("GiB RAM")}
                  {" · "}{(registeredPreview.execution_summary.resources.minimum_gpu_free_bytes / 2 ** 30).toFixed(2)} {studioText("GiB GPU")}
                </div>}
                {registeredPreview.execution_summary?.steps_per_seed != null && <div>
                  {studioText("Steps per seed")} · {registeredPreview.execution_summary.steps_per_seed.toLocaleString()}
                  {" · "}{studioText("Seeds")} · {registeredPreview.execution_summary.seeds.join(", ")}
                </div>}
                {registeredPreview.execution_summary?.gpu_sample_interval_seconds != null && <div>
                  {studioText("Host GPU sampling interval")} · {registeredPreview.execution_summary.gpu_sample_interval_seconds}s
                </div>}
                <div>{studioText("Output scope")} · {registeredPreview.execution_summary?.outputs?.join(", ")}</div>
                <div>{studioText("Cost and duration unavailable without a verified rate and runtime measurement.")}</div>
              </div>
            )}
          </div>

          <div style={{ display: "flex", gap: 4, marginBottom: 10, borderBottom: "1px solid var(--border)", paddingBottom: 6 }}>
            {(
              [
                ["core", "1. Core & Arch"],
                ["finetune", "2. Fine-Tuning"],
                ["hyper", "3. Hyperparams & Risk"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                className={`btn btn-sm ${formSection === key ? "" : "btn-sec"}`}
                onClick={() => setFormSection(key)}
              >
                {studioText(label)}
              </button>
            ))}
          </div>

          {formSection === "core" && (
            <div className="form-grid">
              <div className="field">
                <label>{studioText("Registered empirical study")}</label>
                <select value={studyId} onChange={(e) => setStudyId(e.target.value)}>
                  <option value="">{studioText("Select a study")}</option>
                  {studies.map((id) => <option key={id} value={id}>{id}</option>)}
                </select>
              </div>
              <div className="field">
                <label>{studioText("Variant")}</label>
                <select value={variant} onChange={(e) => setVariant(e.target.value)}>
                  {(schema?.variants || [{ id: "default" }]).map((v: any) => (
                    <option key={v.id} value={v.id}>{v.id}</option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label>{studioText("Algorithm")}</label>
                <select value={algo} onChange={(e) => setAlgo(e.target.value)}>
                  <option value="ppo">{studioText("PPO")}</option>
                  <option value="sac">{studioText("SAC")}</option>
                </select>
              </div>
              <div className="field">
                <label>{studioText("Encoder Arch")}</label>
                <select value={arch} onChange={(e) => setArch(e.target.value)}>
                  <option value="">{studioText("Config default")}</option>
                  {(schema?.architectures || ["tcn", "gru", "transformer", "mtf"]).map((a: string) => (
                    <option key={a} value={a}>{a}</option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label>{studioText("Symbol")}</label>
                <input value={symbol} readOnly title={studioText("Primary symbol from workspace configuration")} />
              </div>
              <div className="field">
                <label>{studioText("Timesteps")}</label>
                <input type="number" value={steps} onChange={(e) => setSteps(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>{studioText("Seeds (comma-sep)")}</label>
                <input value={seeds} onChange={(e) => setSeeds(e.target.value)} placeholder={studioText("42, 43, 44")} />
              </div>
              <div className="field">
                <label>{studioText("Device")}</label>
                <select value={device} onChange={(e) => setDevice(e.target.value)}>
                  <option value="auto">{studioText("auto")}</option>
                  <option value="cpu">{studioText("cpu")}</option>
                  <option value="cuda">{studioText("cuda")}</option>
                </select>
              </div>
              <div className="field">
                <label>{studioText("Parallel Envs (n_envs)")}</label>
                <input type="number" min={1} max={64} value={nEnvs} onChange={(e) => setNEnvs(Number(e.target.value))} />
              </div>
              <div className="field" style={{ gridColumn: "1 / -1", display: "flex", gap: 12, alignItems: "center", justifyContent: "flex-start" }}>
                <label style={{ display: "inline-flex", gap: 6, alignItems: "center", margin: 0, width: "auto" }}>
                  <input type="checkbox" disabled title={studioText("Walk-forward execution unavailable")} checked={walkForward} onChange={(e) => setWalkForward(e.target.checked)} style={{ width: "auto" }} />{studioText("Purged Walk-Forward CV")}</label>
                {walkForward && (
                  <label style={{ display: "inline-flex", gap: 6, alignItems: "center", margin: 0 }}>{studioText("Folds:")}<input type="number" min={2} max={12} value={wfSplits} onChange={(e) => setWfSplits(Number(e.target.value))} style={{ width: 52 }} />
                  </label>
                )}
              </div>
            </div>
          )}

          {formSection === "finetune" && (
            <fieldset disabled title={studioText("Fine-tuning and resume unavailable")} className="form-grid">
              <div className="field" style={{ gridColumn: "1 / -1" }}>
                <label>{studioText("Fine-Tuning Mode")}</label>
                <select value={fineTuneMode} onChange={(e) => setFineTuneMode(e.target.value as any)}>
                  <option value="scratch">{studioText("From Scratch (no checkpoint)")}</option>
                  <option value="warm_start">{studioText("Warm-Start Weights (fine-tune new objective)")}</option>
                  <option value="resume">{studioText("Resume Checkpoint + Optimizer State")}</option>
                </select>
              </div>
              <div className="field" style={{ gridColumn: "1 / -1" }}>
                <label>{studioText("Base Checkpoint")}</label>
                <select value={ckpt} onChange={(e) => setCkpt(e.target.value)}>
                  <option value="">{studioText("None selected")}</option>
                  {(schema?.checkpoints || []).map((p: string) => (
                    <option key={p} value={p}>{p}</option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label>{studioText("LR Schedule")}</label>
                <select value={lrSchedule} onChange={(e) => setLrSchedule(e.target.value)}>
                  <option value="constant">{studioText("constant")}</option>
                  <option value="linear_decay">{studioText("linear_decay")}</option>
                  <option value="cosine_warmup">{studioText("cosine_warmup")}</option>
                </select>
              </div>
              <div className="field">
                <label>{studioText("Fine-Tune LR Mult")}</label>
                <input type="number" step="0.1" min={0.01} max={5} value={lrMultiplier} onChange={(e) => setLrMultiplier(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>{studioText("Target KL (0=off)")}</label>
                <input type="number" step="0.005" min={0} value={targetKl} onChange={(e) => setTargetKl(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>{studioText("Max Grad Norm")}</label>
                <input type="number" step="0.1" min={0.05} value={maxGradNorm} onChange={(e) => setMaxGradNorm(Number(e.target.value))} />
              </div>
              <div className="field" style={{ gridColumn: "1 / -1" }}>
                <label style={{ display: "inline-flex", gap: 6, alignItems: "center", margin: 0 }}>
                  <input type="checkbox" checked={freezeEncoder} onChange={(e) => setFreezeEncoder(e.target.checked)} />{studioText("Freeze Feature Extractor / Encoder Layers")}</label>
              </div>
            </fieldset>
          )}

          {formSection === "hyper" && (
            <div className="form-grid">
              <div className="field">
                <label>{studioText("Learning Rate")}</label>
                <input type="number" step="0.00005" value={lr} onChange={(e) => setLr(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>{studioText("Batch Size")}</label>
                <select value={batch} onChange={(e) => setBatch(Number(e.target.value))}>
                  {[32, 64, 128, 256, 512].map((b) => (
                    <option key={b} value={b}>{b}</option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label>{studioText("Gamma")}</label>
                <input type="number" step="0.005" value={gamma} onChange={(e) => setGamma(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>{studioText("GAE Lambda")}</label>
                <input type="number" step="0.01" value={gaeLambda} onChange={(e) => setGaeLambda(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>{studioText("Clip Range (PPO)")}</label>
                <input type="number" step="0.02" value={clipRange} onChange={(e) => setClipRange(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>{studioText("Entropy Coef")}</label>
                <input type="number" step="0.001" value={entCoef} onChange={(e) => setEntCoef(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>{studioText("n_steps")}</label>
                <input type="number" value={nSteps} onChange={(e) => setNSteps(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>{studioText("n_epochs")}</label>
                <input type="number" value={nEpochs} onChange={(e) => setNEpochs(Number(e.target.value))} />
              </div>
              <div className="field" style={{ gridColumn: "1 / -1" }}>
                <label>{studioText("Reward Function")}</label>
                <select disabled title={studioText("Reward overrides unavailable")} value={rewardType} onChange={(e) => setRewardType(e.target.value)}>
                  {(schema?.reward?.available_types || ["equity_log_growth", "dsr", "sweep"]).map((r: string) => (
                    <option key={r} value={r}>{r}</option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label>{studioText("Daily Loss Limit ($)")}</label>
                <input type="number" disabled title={studioText("Risk overrides unavailable")} value={dllUsd || ""} placeholder={studioText("Unavailable")} onChange={(e) => setDllUsd(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>{studioText("Max Drawdown ($)")}</label>
                <input type="number" disabled title={studioText("Risk overrides unavailable")} value={maxDdUsd || ""} placeholder={studioText("Unavailable")} onChange={(e) => setMaxDdUsd(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>{studioText("Max Position (lots)")}</label>
                <input type="number" disabled title={studioText("Risk overrides unavailable")} value={maxPos || ""} placeholder={studioText("Unavailable")} onChange={(e) => setMaxPos(Number(e.target.value))} />
              </div>
            </div>
          )}

          {schema?.split && (
            <div className="muted" style={{ fontSize: 10.5, marginTop: 8 }}>{studioText("Split: Train ")}<b>{schema.split.train_start} → {schema.split.train_end}</b>{studioText(" · Locked OOS (read-only)")}{" "}
              <b className="neg">{schema.split.test_start} → {schema.split.test_end}</b>
            </div>
          )}

          <div style={{ display: "flex", gap: 6, marginTop: 9, flexWrap: "wrap" }}>
            <button className="btn btn-sec btn-sm" id="btn-train-preview" disabled={!schema} onClick={previewCommand}>{studioText("Preview Cmd")}</button>
            <button disabled={!schema} onClick={previewCommand} className="btn btn-sec btn-sm" style={{ flex: 1 }}>{studioText("Validate (Dry-Run)")}</button>
            <button disabled title={studioText("Register a revision to submit this draft")} className="btn btn-sec btn-sm" style={{ flex: 1 }}>{studioText("Start Training")}</button>
          </div>

          {ckpt && (
            <div style={{ display: "flex", gap: 6, marginTop: 6 }}>
              <button className="btn btn-sec btn-sm" style={{ flex: 1 }} disabled title={studioText("Evaluation admission unavailable")}>{studioText("Eval Checkpoint (Dev/Val)")}</button>
              <button className="btn btn-sm" style={{ flex: 1 }} disabled title={studioText("Checkpoint promotion unavailable")}>{studioText("Promote → Terminal Copilot")}</button>
            </div>
          )}

          <div className="muted" style={{ marginTop: 7, fontSize: 11.5 }}>{studioText(trainMsg.key, trainMsg.values)}</div>

          {previewOut && (
            <div style={{ marginTop: 8 }}>
              {previewOut.blocking_reasons?.length > 0 && (
                <ul className="banner banner-warn">
                  {previewOut.blocking_reasons.map((reason: string) => <li key={reason}>{reason}</li>)}
                </ul>
              )}
              {previewOut.warnings?.length > 0 && (
                <div className="banner banner-warn" style={{ marginBottom: 4, fontSize: 11 }}>
                  {previewOut.warnings.join(" | ")}
                </div>
              )}
              <pre className="log-box" style={{ maxHeight: 90, fontSize: 10.5 }}>
                {previewOut.command_preview}{"\n"}{studioText("Config ")}{studioText("SHA-256: ")}{previewOut.resolved_config_sha256}
              </pre>
            </div>
          )}

          <div style={{ marginTop: 8, paddingTop: 8, borderTop: "1px solid var(--border)" }}>
            <div className="muted" style={{ fontWeight: 600, marginBottom: 4, fontSize: 11 }}>{studioText("Promoted causal features (binding unavailable):")}</div>
            <div id="tr-promoted-features" style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
              {promotedFeatures.length ? (
                promotedFeatures.map((n) => {
                  const active = selectedFeatures.includes(n);
                  return (
                    <button
                      key={n}
                      className="badge b-info"
                      style={{ border: "none" }}
                      disabled title={studioText("Feature binding unavailable")}
                    >
                      {active ? "✓ " : ""}{n}
                    </button>
                  );
                })
              ) : (
                <span className="muted" style={{ fontSize: 11 }}>{studioText("No features promoted yet (promote from Data Lab).")}</span>
              )}
            </div>
          </div>
        </div>

        <div className="card">
          <h3>{studioText("Training draft matrix")}</h3>
          <div className="form-grid">
            <label>{studioText("Configuration ")}<input value={planConfig} onChange={e => setPlanConfig(e.target.value)} /></label>
            <label>{studioText("Walk-forward folds ")}<input type="number" min={0} max={20} value={planFolds} onChange={e => setPlanFolds(Number(e.target.value))} /></label>
            {planFolds > 0 && <>
              <label>{studioText("Purge bars ")}<input type="number" min={0} value={planPurge} onChange={e => setPlanPurge(Number(e.target.value))} /></label>
              <label>{studioText("Embargo bars ")}<input type="number" min={0} value={planEmbargo} onChange={e => setPlanEmbargo(Number(e.target.value))} /></label>
              <label>{studioText("Label horizon ")}<input type="number" min={0} value={planHorizon} onChange={e => setPlanHorizon(Number(e.target.value))} /></label>
              <label>{studioText("Steps per fold, 0 for default ")}<input type="number" min={0} value={planFoldSteps} onChange={e => setPlanFoldSteps(Number(e.target.value))} /></label>
            </>}
          </div>
          <button className="btn btn-sec" onClick={resolvePlan}>{studioText("Resolve draft")}</button>
          {planOut && <pre className="log-box">{JSON.stringify(planOut, null, 2)}</pre>}
        </div>
        <div className="card">
          <h3>{studioText("Registered development HPO")}</h3>
          <input placeholder={studioText("Registered study ID")} value={hpoStudy} onChange={e => setHpoStudy(e.target.value)} />
          <button className="btn btn-sec" onClick={() => apiPost("/api/hpo/development", { study_id: hpoStudy })
            .then(setHpoOut).catch(e => onToast(e.message, "warn"))}>{studioText("Evaluate registered folds")}</button>
          {hpoOut?.status === "development_diagnostic" && <pre className="log-box">{JSON.stringify(hpoOut, null, 2)}</pre>}
        </div>
        <div className="card">
          <h3>
            <span>{studioText("Synthetic HPO preview")}</span>
            <span className="badge b-info">{studioText("Random · preview only")}</span>
          </h3>
          <p className="muted">{studioText("Mathematical preview only. No market data, training, or walk-forward evaluation is used. Scores cannot select parameters.")}</p>
          <div className="form-grid" style={{ marginBottom: 8 }}>
            <div className="field">
              <label>{studioText("Trials")}</label>
              <input type="number" min={2} max={60} value={hpoTrials} onChange={(e) => setHpoTrials(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>{studioText("Sampler")}</label>
              <select disabled value="random"><option value="random">{studioText("Random")}</option></select>
            </div>
            <div className="field">
              <label>{studioText("Objective")}</label>
              <select disabled value="synthetic_penalty"><option value="synthetic_penalty">{studioText("Synthetic penalty")}</option></select>
            </div>
          </div>
          <div style={{ display: "grid", gap: 6, fontSize: 11, marginBottom: 8 }}>
            <label style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
              <input type="checkbox" checked={tuneLr} onChange={(e) => setTuneLr(e.target.checked)} style={{ width: "auto" }} />
              <span style={{ minWidth: 42 }}>{studioText("LR:")}</span>
              <input type="number" step="0.00005" value={lrLow} onChange={(e) => setLrLow(Number(e.target.value))} style={{ width: 96 }} />
              → <input type="number" step="0.0005" value={lrHigh} onChange={(e) => setLrHigh(Number(e.target.value))} style={{ width: 96 }} />
            </label>
            <label style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
              <input type="checkbox" checked={tuneGamma} onChange={(e) => setTuneGamma(e.target.checked)} style={{ width: "auto" }} />
              <span style={{ minWidth: 42 }}>{studioText("Gamma:")}</span>
              <input type="number" step="0.01" value={gammaLow} onChange={(e) => setGammaLow(Number(e.target.value))} style={{ width: 96 }} />
              → <input type="number" step="0.005" value={gammaHigh} onChange={(e) => setGammaHigh(Number(e.target.value))} style={{ width: 96 }} />
            </label>
            <label style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
              <input type="checkbox" checked={tuneClip} onChange={(e) => setTuneClip(e.target.checked)} style={{ width: "auto" }} />
              <span style={{ minWidth: 42 }}>{studioText("Clip:")}</span>
              <input type="number" step="0.05" value={clipLow} onChange={(e) => setClipLow(Number(e.target.value))} style={{ width: 96 }} />
              → <input type="number" step="0.05" value={clipHigh} onChange={(e) => setClipHigh(Number(e.target.value))} style={{ width: 96 }} />
            </label>
            <label style={{ display: "flex", gap: 6, alignItems: "center" }}>
              <input type="checkbox" checked={tuneBatch} onChange={(e) => setTuneBatch(e.target.checked)} style={{ width: "auto" }} />{studioText("Batch Size: [64, 128, 256, 512]")}</label>
          </div>
          <div style={{ display: "flex", gap: 6 }}>
            <button className="btn btn-sm" id="btn-run-hpo" onClick={runHpo}>{studioText("Preview synthetic scores")}</button>

          </div>
          {hpoOut && (
            <div style={{ marginTop: 8 }}>
              <div className="banner banner-warn">{studioText("Synthetic scores · selection unavailable")}</div>
              <div className="scroll-box" style={{ maxHeight: 130, marginTop: 6 }}>
                <table className="grid">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>{studioText("Synthetic score")}</th>
                      <th>{studioText("Params")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(hpoOut.trials || []).map((t: any) => (
                      <tr key={t.trial_index}>
                        <td>{t.trial_index}</td>
                        <td className="num">{t.score.toFixed(4)}</td>
                        <td style={{ fontSize: 10, fontFamily: "monospace" }}>
                          {Object.entries(t.params)
                            .map(([k, v]) => `${k}=${typeof v === "number" ? Number(v).toPrecision(3) : v}`)
                            .join(", ")}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>

      <div>
        <div className="card">
          <h3>
            <span>{studioText("Discovered Runs & Visual Comparison")}</span>
            <div style={{ display: "flex", gap: 6 }}>
              <button className="btn btn-sm" onClick={compareRuns}>{studioText("Compare Selected")}</button>
              <button className="btn btn-sec btn-sm" onClick={refresh}>{studioText("Refresh")}</button>
            </div>
          </h3>
          {refreshError && <div className="banner banner-warn">{studioText("Run and job resources unavailable. Displayed data may be stale.")}</div>}
          <div className="scroll-box" style={{ maxHeight: 170 }}>
            <table className="grid">
              <thead>
                <tr>
                  <th />
                  <th>{studioText("Run")}</th>
                  <th>{studioText("Progress")}</th>
                  <th>{studioText("Manifest")}</th>
                  <th>{studioText("Metrics")}</th>
                </tr>
              </thead>
              <tbody>
                {runs.length ? (
                  runs.map((x) => (
                    <tr key={x.path}>
                      <td>
                        <input
                          type="checkbox"
                          checked={selectedRuns.includes(x.path)}
                          onChange={(e) =>
                            setSelectedRuns(
                              e.target.checked
                                ? [...selectedRuns, x.path]
                                : selectedRuns.filter((p) => p !== x.path)
                            )
                          }
                        />
                      </td>
                      <td>{x.name}</td>
                      <td>{x.has_progress_csv ? studioText("Yes") : "-"}</td>
                      <td>{x.has_manifest_json ? studioText("Yes") : "-"}</td>
                      <td>{x.has_metrics_json ? studioText("Yes") : "-"}</td>
                    </tr>
                  ))
                ) : (
                  <tr><td colSpan={5} className="muted">{refreshError ? studioText("Runs unavailable.") : studioText("No runs found in outputs/.")}</td></tr>
                )}
              </tbody>
            </table>
          </div>

          {compareOut && (
            <div style={{ marginTop: 8 }}>
              {compareOut.protocol_warnings?.length > 0 && (
                <div className="banner banner-warn" style={{ marginBottom: 6, fontSize: 11 }}>
                  {compareOut.protocol_warnings.join(" ")}
                </div>
              )}
              {compareOut.table_rows && (
                <div className="scroll-box" style={{ maxHeight: 160 }}>
                  <table className="grid">
                    <thead>
                      <tr>
                        <th>{studioText("Metric")}</th>
                        {(compareOut.runs || []).map((r: any) => (
                          <th key={r.path}>{r.path.split("/").slice(-1)[0]}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {compareOut.table_rows.map((row: any) => (
                        <tr key={row.metric}>
                          <td><b>{row.metric}</b></td>
                          {(compareOut.runs || []).map((r: any) => {
                            const val = row.values?.[r.path];
                            const isBest = row.best_run_path === r.path && val !== null;
                            return (
                              <td key={r.path} className="muted">
                                {val === null || val === undefined ? studioText("Unavailable") : Number(val).toFixed(4)}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              <MiniLineChart
                series={(compareOut.curves || []).map((c: any, idx: number) => ({
                  label: c.path.split("/").slice(-1)[0],
                  color: CURVE_COLORS[idx % CURVE_COLORS.length],
                  values: c.rewards || [],
                }))}
                emptyText="Selected runs have no reward curve series yet."
              />
            </div>
          )}
        </div>

        <div className="card">
          <h3>
            <span>{studioText("Managed Job Queue, Live Curves & Logs")}</span>
            <button className="btn btn-sec btn-sm" onClick={refresh}>{studioText("Refresh")}</button>
          </h3>
          <div className="scroll-box" style={{ maxHeight: 150, marginBottom: 8 }}>
            <table className="grid">
              <thead>
                <tr>
                  <th>{studioText("ID")}</th>
                  <th>{studioText("Kind")}</th>
                  <th>{studioText("Status")}</th>
                  <th>{studioText("Exit")}</th>
                  <th>{studioText("Actions")}</th>
                </tr>
              </thead>
              <tbody>
                {jobs.length ? (
                  jobs.map((j) => (
                    <tr key={j.job_id}>
                      <td>{j.job_id}</td>
                      <td>{j.kind}</td>
                      <td>
                        <span
                          className={`badge ${
                            j.status === "failed" || j.status === "canceled"
                                ? "b-bad"
                                : "b-info"
                          }`}
                        >
                          {j.status}
                        </span>
                      </td>
                      <td>{j.exit_code ?? "-"}</td>
                      <td style={{ whiteSpace: "nowrap" }}>
                        <button className="btn btn-sec btn-sm" onClick={() => viewJob(j.job_id)} style={{ marginRight: 3 }}>{studioText("Logs")}</button>
                        {(j.status === "running" || j.status === "queued") && (
                          <button className="btn btn-bad btn-sm" onClick={() => cancelJob(j.job_id)}>{studioText("Stop")}</button>
                        )}
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr><td colSpan={5} className="muted">{refreshError ? studioText("Jobs unavailable.") : studioText("No background jobs yet.")}</td></tr>
                )}
              </tbody>
            </table>
          </div>
          {jobMetrics.length >= 2 && (
            <div style={{ marginBottom: 8 }}>
              <MiniLineChart
                series={[
                  {
                    label: "ep_rew_mean",
                    color: "#22c55e",
                    values: jobMetrics.map((p) => p.ep_rew_mean).filter((v) => typeof v === "number"),
                  },
                  {
                    label: "policy_loss",
                    color: "#f59e0b",
                    values: jobMetrics.map((p) => p.policy_loss).filter((v) => typeof v === "number"),
                  },
                  {
                    label: "value_loss",
                    color: "#3b82f6",
                    values: jobMetrics.map((p) => p.value_loss).filter((v) => typeof v === "number"),
                  },
                ]}
                height={100}
              />
            </div>
          )}
          {activeJobId && activeJobMeta?.kind === "train" && <div>
            <h4>{studioText("Training diagnostics")}</h4>
            <p className="muted">{studioText("Training-prefix monitors are separate from frozen evaluation.")}</p>
            {jobDiagnostics.length ? jobDiagnostics.map(run => <div key={run.path}>
              <p>{run.path}{studioText(" · Seed ")}{run.seed ?? studioText("unknown")}{studioText(" · Actual device ")}{run.device_actual ?? studioText("unknown")}</p>
              <pre className="log-box">{JSON.stringify({
                diagnostics: run.diagnostics, training_prefix_monitor: run.training_prefix_monitor,
              }, null, 2)}</pre>
            </div>) : <p className="muted">{studioText("No job-scoped diagnostic artifacts available.")}</p>}
          </div>}
          <div className="log-box">{jobLog}</div>
        </div>
      </div>
    </div>
  );
};
