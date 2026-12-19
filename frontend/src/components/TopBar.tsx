import { useEffect, useState } from "react";
import { Popover, Tooltip } from "@mui/material";
import HelpOutlineRounded from "@mui/icons-material/HelpOutlineRounded";
import CloseRounded from "@mui/icons-material/CloseRounded";
import CompareArrowsRounded from "@mui/icons-material/CompareArrowsRounded";
import FolderOpenRounded from "@mui/icons-material/FolderOpenRounded";
import ManageSearchRounded from "@mui/icons-material/ManageSearchRounded";
import BarChartRounded from "@mui/icons-material/BarChartRounded";
import TuneRounded from "@mui/icons-material/TuneRounded";
import ExpandMoreRounded from "@mui/icons-material/ExpandMoreRounded";
import ArrowForwardRounded from "@mui/icons-material/ArrowForwardRounded";
import { VALID_BSA_CUTOFFS } from "../types";
import type { ActiveTab, BsaCutoff, HealthResponse, ReviewToggleDelta } from "../types";
import { Impact } from "./ReviewToggleDeltaBar";

const key = "cohort-lens.guide-preview.v1";

function previewNeeded() {
  try { return !localStorage.getItem(key); } catch { return true; }
}

export function TopBar({ tab, inspector, records, health, offline, onGuide }: {
  tab: ActiveTab; inspector: string; records: string;
  health: HealthResponse | null; offline: boolean; onGuide: () => void;
}) {
  const [preview, setPreview] = useState(previewNeeded);
  const [paused, setPaused] = useState(false);

  function dismiss() {
    setPreview(false);
    try { localStorage.setItem(key, "seen"); } catch { /* Private browsing */ }
  }

  useEffect(() => {
    if (!preview || paused || !health) return;
    const timer = window.setTimeout(dismiss, 20000);
    return () => window.clearTimeout(timer);
  }, [preview, paused, health]);

  const open = () => { dismiss(); onGuide(); };
  const nav = [
    { id: "compare", name: "Compare", Icon: CompareArrowsRounded, href: "#compare" },
    { id: "records", name: "Records", Icon: FolderOpenRounded, href: records },
    { id: "inspector", name: "Inspector", Icon: ManageSearchRounded, href: inspector },
    { id: "evaluation", name: "Evaluation", Icon: BarChartRounded, href: "#evaluation" },
  ];
  return (
    <>
      <header>
        <div className="wrap header-inner">
          <a className="brand" href="#compare">
            <svg width="38" height="36" viewBox="0 0 38 36" aria-hidden="true">
              <circle cx="14" cy="18" r="13.5" fill="#4e50d8" />
              <circle cx="24" cy="18" r="13.5" fill="#31c3b0" />
              <path d="M19 5.46a13.5 13.5 0 0 1 0 25.08 13.5 13.5 0 0 1 0-25.08" fill="#283897" />
              <circle cx="19" cy="18" r="4" fill="white" />
            </svg>
            Cohort Lens
          </a>
          <nav aria-label="Workspace">
            {nav.map(({ id, name, Icon, href }) => (
              <a key={id} href={href} aria-current={tab === id ? "page" : undefined}>
                <Icon fontSize="small" />{name}
              </a>
            ))}
          </nav>
          <div className="head-actions">
            <Tooltip title={health ? `Dataset ${health.dataset_version} · Model ${health.model_version} · Rules ${health.rules_version}` : "API connection"}>
              <span className="health" role="status"><i className={health ? "online" : offline ? "offline" : ""} />
                {health ? "Live" : offline ? "Offline" : "Connecting"}</span>
            </Tooltip>
            <button onClick={open} className="guide-button" aria-label="Open guide">
              <HelpOutlineRounded fontSize="small" /> Guide
            </button>
          </div>
        </div>
      </header>
      {preview && <aside className="preview" aria-label="Quick start"
        onMouseEnter={() => setPaused(true)} onMouseLeave={e => setPaused(e.currentTarget.contains(document.activeElement))}
        onFocus={() => setPaused(true)} onBlur={e => setPaused(e.currentTarget.contains(e.relatedTarget))}>
        <div className="wrap">
          <span>New to Cohort Lens?</span>
          <button className="link" onClick={open}>Take a 1-minute tour <ArrowForwardRounded fontSize="inherit" /></button>
          <button className="icon-button" aria-label="Dismiss guide preview" onClick={dismiss}><CloseRounded fontSize="small" /></button>
        </div>
      </aside>}
    </>
  );
}

export function RuleControls({ bsa, onBsa, review, onReview, evaluation, delta, browse }: {
  bsa: BsaCutoff; onBsa: (value: BsaCutoff) => void;
  review: boolean; onReview: (value: boolean) => void;
  evaluation: boolean; delta?: ReviewToggleDelta; browse: (group: string) => void;
}) {
  const [anchor, setAnchor] = useState<HTMLButtonElement | null>(null);
  const close = () => setAnchor(null);
  return (
    <>
      <button className="btn rules" title="Change cohort rules" onClick={e => setAnchor(e.currentTarget)}
        aria-haspopup="dialog" aria-expanded={!!anchor}>
        <TuneRounded fontSize="small" /> BSA ≥ {bsa}%
        {!evaluation && <span>{review ? "Review on" : "Review off"}</span>}
        <ExpandMoreRounded fontSize="small" />
      </button>
      <Popover open={!!anchor} anchorEl={anchor} onClose={close}
        anchorOrigin={{ vertical:"bottom", horizontal:"right" }} transformOrigin={{vertical:"top", horizontal:"right"}}
        slotProps={{ paper: { className: "rule-window", role: "dialog", "aria-label": "Cohort rules" } }}>
        <div className="row"><h2>Cohort rules</h2><button aria-label="Close rules" className="icon-button" onClick={close}><CloseRounded fontSize="small" /></button></div>
        <h3>Minimum body surface area (BSA)</h3>
        <p>How much skin is affected at the latest visit? This threshold only changes chart decisions.</p>
        <div className="switcher" role="group" aria-label="Minimum BSA">
          {VALID_BSA_CUTOFFS.map(n => <button key={n} aria-pressed={bsa === n} onClick={() => onBsa(n)}>{n}%</button>)}
        </div>
        {!evaluation && <>
          <h3>When evidence is unresolved</h3>
          <p>If no other criterion fails, send the record to a reviewer or exclude it automatically.</p>
          <div className="switcher" role="group" aria-label="Decision mode">
            <button aria-pressed={review} onClick={() => onReview(true)}>With review</button>
            <button aria-pressed={!review} onClick={() => onReview(false)}>Strict binary</button>
          </div>
          {delta && <Impact delta={delta} onChanged={() => { close(); browse("changed"); }} />}
        </>}
        <div className="row rule-footer">
          <button className="link" onClick={() => {onBsa(10); if (!evaluation) onReview(true);}}>Reset defaults</button>
          <button className="btn primary" onClick={close}>Done</button>
        </div>
      </Popover>
    </>
  );
}
