import React, { useCallback, useEffect, useRef, useState } from "react";
import { apiGet } from "../api";
import { studioText } from "../i18n";

type Job = { job_id: string; kind: string; status: string };
type IconName = "tasks" | "close" | "refresh" | "arrow";

export function TaskIcon({ name }: { name: IconName }) {
  return <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
    {name === "tasks" && <><rect x="5" y="4" width="14" height="17" rx="2" />
      <path d="M9 4V2h6v2M9 10h6M9 14h6M9 18h3" /></>}
    {name === "close" && <path d="M6 6l12 12M18 6L6 18" />}
    {name === "refresh" && <><path d="M20 7v5h-5M4 17v-5h5" />
      <path d="M5 9a7 7 0 0 1 12-3l3 6M4 12l3 6a7 7 0 0 0 12-3" /></>}
    {name === "arrow" && <path d="M4 12h15m-6-6 6 6-6 6" />}
  </svg>;
}

export function TaskCenter({ onClose, onOpenTraining }: {
  onClose: () => void;
  onOpenTraining: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const mounted = useRef(false);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState(false);
  const refresh = useCallback(async () => {
    try {
      const data = await apiGet<{ jobs: Job[] }>("/api/jobs");
      if (mounted.current) { setJobs(data.jobs || []); setError(false); setLoaded(true); }
    } catch {
      if (mounted.current) { setError(true); setLoaded(true); }
    }
  }, []);
  useEffect(() => {
    mounted.current = true;
    const element = dialog.current;
    const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    element?.showModal();
    void refresh();
    const timer = window.setInterval(() => { if (!document.hidden) void refresh(); }, 3000);
    return () => {
      mounted.current = false;
      window.clearInterval(timer);
      element?.close();
      previousFocus?.focus();
    };
  }, [refresh]);
  return <dialog ref={dialog} className="task-center" aria-labelledby="task-center-title"
    onCancel={event => { event.preventDefault(); onClose(); }}
    onClick={event => { if (event.target === event.currentTarget) onClose(); }}>
    <div className="task-center-inner">
      <header className="task-center-header">
        <span className="task-center-icon"><TaskIcon name="tasks" /></span>
        <div><h2 id="task-center-title">{studioText("Task center")}</h2>
          <p>{studioText("Recent jobs and their status")}</p></div>
        <button type="button" className="task-center-icon-button" aria-label={studioText("Close")}
          onClick={onClose}><TaskIcon name="close" /></button>
      </header>
      <section className="task-center-content" aria-live="polite">
        {error ? <p role="alert">{studioText("Job list could not be loaded")}</p> :
          !loaded ? <p>{studioText("Loading...")}</p> :
          jobs.length ? <ul className="task-center-list">{jobs.map(job =>
            <li key={job.job_id}><div><strong>{job.kind}</strong><small>{job.job_id}</small></div>
              <span className="task-center-status" data-status={job.status}>{job.status}</span></li>)}</ul> :
          <div className="task-center-empty"><span><TaskIcon name="tasks" /></span>
            <p>{studioText("No recorded jobs")}</p></div>}
      </section>
      <footer className="task-center-footer">
        <button type="button" className="btn btn-sec" onClick={() => void refresh()}>
          <TaskIcon name="refresh" />{studioText("Refresh jobs")}</button>
        <button type="button" className="btn btn-ok" onClick={onOpenTraining}>
          {studioText("Open training workspace")}<TaskIcon name="arrow" /></button>
      </footer>
    </div>
  </dialog>;
}
