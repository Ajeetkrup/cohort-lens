import { useEffect, useRef, useState } from "react";
import { Alert, LinearProgress } from "@mui/material";
import ArrowForwardRounded from "@mui/icons-material/ArrowForwardRounded";
import ExpandMoreRounded from "@mui/icons-material/ExpandMoreRounded";
import { fetchRecord } from "../api";
import { dateLabel, formatDispenseStatus, formatMedClass, states } from "../format";
import type { BsaCutoff, CohortRecordSummary, CriterionKey, CriterionResult, RecordDetail } from "../types";
import { StatusBadge } from "./StatusBadge";
import { NoteViewer, RawFindings, quoteContext, verifiedFindings } from "./NoteViewer";

function Structured({record, selected}: {record: RecordDetail; selected: CriterionResult}) {
  return (
    <details>
      <summary>Diagnosis codes &amp; prescription fills <ExpandMoreRounded /></summary>
      <ul>{record.structured_reasons.map(reason => <li key={reason}>{reason}</li>)}</ul>
      <h3>Conditions</h3>
      <div className="scroll">
        <table className="data-table">
          <thead><tr><th>Code</th><th>Condition</th><th>Status</th><th>Verification</th><th>Recorded</th></tr></thead>
          <tbody>{record.conditions.map(c => <tr key={c.id}>
            <td>{c.code}</td><td>{c.display}</td><td>{c.clinical_status}</td>
            <td>{c.verification_status ?? "—"}</td><td>{dateLabel(c.recorded_date)}</td>
          </tr>)}</tbody>
        </table>
      </div>
      {!record.conditions.length && <p>No conditions recorded.</p>}
      <h3>12-month fill history · {record.dispense_history_complete ? "Complete" : "Incomplete"}</h3>
      {record.dispenses.length ? <div className="scroll">
        <table className="data-table">
          <thead><tr><th>Medication</th><th>Class</th><th>Status</th><th>Fill date</th><th>Days</th></tr></thead>
          <tbody>{record.dispenses.map(d => <tr key={d.id} className={selected.related_dispense_ids.includes(d.id) ? "related" : ""}>
            <td>{d.medication_name}</td><td>{formatMedClass(d.medication_class)}</td>
            <td>{formatDispenseStatus(d.status)}</td><td>{dateLabel(d.when_handed_over)}</td><td>{d.days_supply ?? "—"}</td>
          </tr>)}</tbody>
        </table>
      </div> : <p>No prescription fills recorded.</p>}
    </details>
  );
}

function addedExplanation(summary: CohortRecordSummary) {
  const gaps = [];
  if (!summary.active_l40_0) gaps.push("an active L40.0 diagnosis code");
  if (!summary.completed_topical_fills) gaps.push("a completed topical fill");
  return gaps.length
    ? "All four chart criteria passed. The screen found no record of " + gaps.join(" or ") + "."
    : "All four chart criteria passed. Expand diagnosis codes and fills to see why the screen excluded this record.";
}

export function RecordPane({summary, bsa, review}: {
  summary: CohortRecordSummary;
  bsa: BsaCutoff;
  review: boolean;
}) {
  const patientId = summary.patient_id;
  const [record, setRecord] = useState<RecordDetail | null>(null);
  const [error, setError] = useState(false);
  const [retry, setRetry] = useState(0);
  const [choice, setChoice] = useState<CriterionKey>();
  const notesRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const controller = new AbortController();
    setError(false);
    fetchRecord(patientId,bsa,review,controller.signal)
      .then(data => { if (!controller.signal.aborted) setRecord(data); })
      .catch(() => { if (!controller.signal.aborted) setError(true); });
    return () => controller.abort();
  }, [patientId,bsa,review,retry]);

  if (error) return <Alert severity="error" action={<button className="link" onClick={() => setRetry(retry+1)}>Retry</button>}>Couldn’t load this record.</Alert>;
  if (!record) return <LinearProgress aria-label="Loading record" />;

  const criteria = record.criteria;
  const selected = criteria.find(c => c.key === choice) ?? criteria.find(c => c.raw_status === "Failed")
    ?? criteria.find(c => c.raw_status === "Unresolved") ?? criteria[0];
  const findings = verifiedFindings(record);
  const missing = selected.missing_evidence;
  const excerpt = quoteContext(record.notes, findings, selected);
  return (
    <>
      <div className="verdict">
        <span>Codes &amp; fills <StatusBadge value={record.structured_decision} /></span>
        <ArrowForwardRounded fontSize="small" />
        <span>
          <span>
            After{" "}
            <button
              type="button"
              className="verdict-link"
              onClick={() => {
                notesRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
                notesRef.current?.focus({ preventScroll: true });
              }}
            >
              dermatology notes
            </button>
          </span>
          <StatusBadge value={record.chart_decision} />
        </span>
        {record.compare_cell === "added_by_notes" && <p className="added-reason">{addedExplanation(summary)}</p>}
      </div>
      {record.contract_errors.length > 0 || findings.length !== record.findings.length ?
        <Alert severity="error">Some evidence failed verification and is hidden.</Alert> : null}
      <div className="evidence">
        <div>
          <h2>Eligibility criteria</h2>
          <div className="checklist">
            {criteria.map(c => <button key={c.key} aria-pressed={c === selected}
              onClick={() => setChoice(c.key)}>
              {c.label}<StatusBadge value={c.effective_status}/>
            </button>)}
          </div>
          <div className="reason" aria-live="polite">
            <h3>{states[selected.resolution_state]}</h3>
            {excerpt && <q>{excerpt}</q>}
            <p>{selected.conflict_summary ?? selected.rationale}</p>
            {missing.filter(m => !selected.rationale.includes(m.reason)).map(m => <p key={m.reason}>{m.reason}</p>)}
            {selected.mapped_by_review_off && <p><strong>Unresolved.</strong> Strict binary counts this criterion as failed.</p>}
          </div>
        </div>
        <NoteViewer notes={record.notes} findings={findings} selected={selected} onSelect={setChoice} sectionRef={notesRef} />
      </div>
      <Structured record={record} selected={selected} />
      <details>
        <summary>Raw span predictions ({findings.length}) <ExpandMoreRounded /></summary>
        <p>Reference decision · {record.gold_decision}. Confidence scores are uncalibrated and do not affect the rules.</p>
        <RawFindings findings={findings} selected={selected} onSelect={setChoice} />
      </details>
    </>
  );
}
