import { useEffect, useState } from "react";
import { Alert, LinearProgress } from "@mui/material";
import PlayArrowRounded from "@mui/icons-material/PlayArrowRounded";
import ExpandMoreRounded from "@mui/icons-material/ExpandMoreRounded";
import LockOutlined from "@mui/icons-material/LockOutlined";
import FactCheckOutlined from "@mui/icons-material/FactCheckOutlined";
import { runEvaluation } from "../api";
import { formatPercent } from "../format";
import type { BsaCutoff, EvalRunResponse, ModeMetrics, SplitMetrics } from "../types";
import { ConfusionMatrix } from "./ConfusionMatrix";

function SplitSection({split}: {split: SplitMetrics}) {
  const modes = [split.modes.structured_screen, split.modes.chart_strict_binary, split.modes.chart_with_review];
  const trace = split.traceability;
  const refs = split.reference_counts;
  function metric(label: string, value: (m: ModeMetrics) => string | number, help?: string) {
    return <tr><th scope="row">{label}{help && <small>{help}</small>}</th>
      {modes.map(m => <td key={m.mode}>{value(m)}</td>)}</tr>;
  }
  return (
    <>
      <p className="references">Reference decisions · {refs.Match} matches, {refs.Exclude} exclusions and {refs.Review} sent to review ({formatPercent(split.gold_review_share)}).</p>
      <div className="scroll">
        <table className="data-table metrics">
          <thead><tr><th>Measure</th><th>Codes &amp; fills</th><th>Strict binary</th><th>With review</th></tr></thead>
          <tbody>
            {metric("Match precision", m => formatPercent(m.match_precision), "How many predicted matches were correct?")}
            {metric("Match recall", m => formatPercent(m.match_recall), "How many reference matches were found?")}
            {metric("True positives / false positives / false negatives", m => [m.tp,m.fp,m.fn].join(" / "))}
            {metric("Predicted matches / exclusions / reviews", m => [m.predicted_counts.Match,m.predicted_counts.Exclude,m.predicted_counts.Review].join(" / "))}
            <tr><th colSpan={4}>Automatic decisions</th></tr>
            {metric("False matches", m => m.false_matches)}
            {metric("False exclusions", m => m.false_exclusions)}
            {metric("Reference reviews excluded", m => m.forced_exclusions_of_gold_review)}
            <tr><th colSpan={4}>Review workload</th></tr>
            {metric("Sent to review", m => m.deferred_count + " / " + split.n + " (" + formatPercent(m.deferred_share) + ")")}
            {metric("Screen match to review", m => m.screen_match_to_review)}
            {metric("Screen exclusion to review", m => m.screen_exclude_to_review)}
            {metric("50% review limit at 10% BSA", m => m.review_cap_checked ? m.review_cap_exceeded ? "Exceeded" : "Within limit" : "Not checked")}
          </tbody>
        </table>
      </div>
      <div className="trace">{trace.verified_spans} of {trace.total_spans} evidence spans verified ({formatPercent(trace.verification_rate)}). {trace.contract_errors} verification errors.</div>
      <details>
        <summary>Confusion matrices <ExpandMoreRounded /></summary>
        <div className="matrices">{modes.map(m =>
          <ConfusionMatrix key={m.mode} metrics={m} total={split.n} />)}</div>
      </details>
    </>
  );
}

export function EvaluationView({bsa, result, onResult}: {
  bsa: BsaCutoff; result: EvalRunResponse | null; onResult: (data: EvalRunResponse) => void;
}) {
  const [holdout, setHoldout] = useState(false);
  const [run, setRun] = useState<AbortController | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => () => run?.abort(), [run]);

  async function evaluate() {
    const controller = new AbortController();
    setRun(controller);
    setError(false);
    try {
      const data = await runEvaluation(bsa, controller.signal);
      if (!controller.signal.aborted) onResult(data);
    } catch {
      if (!controller.signal.aborted) setError(true);
    } finally {
      if (!controller.signal.aborted) setRun(null);
    }
  }

  return (
    <section className="panel evaluation">
      <div className="row eval-top">
        <div>
          <h2>Screening accuracy</h2>
          <p>Compare codes and fills, strict binary and review at {bsa}% BSA.</p>
        </div>
        <button className="btn primary" onClick={evaluate} disabled={!!run}>
          <PlayArrowRounded fontSize="small" />{run ? "Running…" : "Run evaluation"}
        </button>
      </div>
      {run && <LinearProgress aria-label="Running evaluation" />}
      {error && <Alert severity="error">Evaluation failed. Check the API connection and run again.{result && " Previous results are shown below."}</Alert>}
      {!result && <div className="empty">
        <FactCheckOutlined sx={{fontSize:42}} />
        <h3>Two independent test groups</h3>
        <p>Run the evaluation to see accuracy, errors and review workload for the 60 development records and 20 locked holdout records.</p>
      </div>}
      {result && <>
        {result.bsa_cutoff !== bsa && <Alert severity="warning">These results use {result.bsa_cutoff}% BSA. Run again to score the {bsa}% threshold.</Alert>}
        <div className="run-meta">
          <span>{new Date(result.run_timestamp).toLocaleString()} · {result.duration_ms.toFixed(0)} ms</span>
          <span>Dataset {result.dataset_version} · Model {result.model_version} · Rules {result.rules_version}</span>
        </div>
        <div className="switcher" role="group" aria-label="Evaluation dataset">
          <button aria-pressed={!holdout} onClick={() => setHoldout(false)}>Development ({result.dev.n})</button>
          <button aria-pressed={holdout} onClick={() => setHoldout(true)}>Holdout ({result.holdout.n})</button>
        </div>
        <SplitSection key={String(holdout)} split={holdout ? result.holdout : result.dev} />
      </>}
      <div className="isolation"><LockOutlined fontSize="small" /> Holdout results are aggregate only. Individual records and notes stay locked.</div>
    </section>
  );
}
