import { useEffect, useRef, useState } from "react";
import { Alert, LinearProgress } from "@mui/material";
import { fetchCohort, fetchHealth } from "./api";
import { TopBar, RuleControls } from "./components/TopBar";
import { Guide } from "./components/Guide";
import { CompareView } from "./components/CompareView";
import { RecordsView, defaultList } from "./components/RecordsView";
import { InspectorView } from "./components/InspectorView";
import { EvaluationView } from "./components/EvaluationView";
import { ReviewToggleDeltaBar } from "./components/ReviewToggleDeltaBar";
import type { ActiveTab, BsaCutoff, CohortResponse, EvalRunResponse, HealthResponse } from "./types";

const titles: Record<ActiveTab, string> = {
  compare: "Psoriasis cohort", records: "Patient records",
  inspector: "Record inspector", evaluation: "Evaluation",
};

function readRoute() {
  const [page, first, second] = location.hash.slice(1).split("/");
  const tab: ActiveTab = page === "records" || page === "inspector" || page === "evaluation" ? page : "compare";
  return { tab, first, second };
}

export default function App() {
  const [route, setRoute] = useState(readRoute);
  const [bsa, setBsa] = useState<BsaCutoff>(10);
  const [review, setReview] = useState(true);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [retry, setRetry] = useState(0);
  const [cohort, setCohort] = useState<CohortResponse | null>(null);
  const [error, setError] = useState("");
  const [guide, setGuide] = useState(false);
  const [list, setList] = useState(defaultList);
  const [matrix, setMatrix] = useState(false);
  const [result, setResult] = useState<EvalRunResponse | null>(null);
  const [lastInspection, setLastInspection] = useState("#inspector/PAT-DEV-001");
  const [lastRecords, setLastRecords] = useState("#records");
  const main = useRef<HTMLElement>(null);
  const { tab, first, second } = route;

  useEffect(() => {
    const navigate = () => {
      setRoute(readRoute());
      main.current?.focus({ preventScroll: true });
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", navigate);
    return () => window.removeEventListener("hashchange", navigate);
  }, []);

  useEffect(() => {
    document.title = titles[tab] + " · Cohort Lens";
    if (tab === "inspector") setLastInspection(location.hash);
    if (tab === "records") setLastRecords(location.hash);
  }, [route, tab]);

  useEffect(() => {
    const controller = new AbortController();
    setError("");
    setHealth(null);
    Promise.all([fetchHealth(controller.signal), fetchCohort(bsa, review, controller.signal)])
      .then(([status, data]) => {
        if (controller.signal.aborted) return;
        setHealth(status);
        setCohort(data);
      })
      .catch(() => {
        if (!controller.signal.aborted) setError("Couldn’t load the cohort. Check that the Cohort Lens server is running.");
      });
    return () => controller.abort();
  }, [bsa, review, retry]);

  function browse(group = "") {
    setList(defaultList);
    location.hash = group ? "records/" + group : "records";
  }

  function changeReview(enabled: boolean) {
    setReview(enabled);
    if (!enabled && tab === "records" && first?.includes("review")) browse("changed");
  }

  const data = cohort?.bsa_cutoff === bsa && cohort.review_enabled === review ? cohort : null;
  const description = {
    compare: data
      ? `Adding dermatology notes changed the screening decision for ${data.records.filter(r => r.structured_decision !== r.chart_decision).length} of ${data.total_count} synthetic patients.`
      : "Compare screening decisions before and after reading dermatology notes.",
    records: "Open a record to see the evidence behind its chart decision.",
    inspector: "Select a criterion to see the exact words or missing facts behind it.",
    evaluation: "Check each screening method against the same synthetic reference decisions.",
  };

  return (
    <>
      <TopBar tab={tab} inspector={lastInspection} records={lastRecords} health={health}
        offline={!!error} onGuide={() => setGuide(true)} />
      <main ref={main} tabIndex={-1} className="wrap">
        <div className="page-head">
          <div><h1>{titles[tab]}</h1><p>{description[tab]}</p></div>
          <RuleControls bsa={bsa} onBsa={setBsa} review={review} onReview={changeReview}
            evaluation={tab === "evaluation"} delta={data?.review_toggle_delta} browse={browse} />
        </div>
        {error && <Alert severity="error" action={<button className="link" onClick={() => setRetry(retry + 1)}>Retry</button>}>{error}</Alert>}
        {!data && !error && tab !== "evaluation" && <LinearProgress aria-label="Updating cohort" />}
        {data && !error && <>
          {!review && tab !== "evaluation" && <ReviewToggleDeltaBar delta={data.review_toggle_delta}
            onChanged={() => browse("changed")} onRestore={() => changeReview(true)} />}
          {tab === "compare" && <CompareView cohort={data} browse={browse} matrix={matrix} onMatrix={setMatrix} />}
          {tab === "records" && <RecordsView cohort={data} group={first || ""} list={list}
            update={setList} browse={browse} />}
          {tab === "inspector" && <InspectorView cohort={data} primary={first} secondary={second}
            back={lastRecords} />}
        </>}
        {tab === "evaluation" && <EvaluationView bsa={bsa} result={result} onResult={setResult} />}
      </main>
      <footer className="wrap">Synthetic data only. This fictional cohort rule has no clinical or regulatory validity.</footer>
      {guide && <Guide onClose={() => setGuide(false)} />}
    </>
  );
}
