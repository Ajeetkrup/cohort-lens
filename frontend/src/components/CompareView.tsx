import AccountTreeOutlined from "@mui/icons-material/AccountTreeOutlined";
import GridViewRounded from "@mui/icons-material/GridViewRounded";
import ArrowForwardRounded from "@mui/icons-material/ArrowForwardRounded";
import ChevronRightRounded from "@mui/icons-material/ChevronRightRounded";
import AddCircleOutlineRounded from "@mui/icons-material/AddCircleOutlineRounded";
import RemoveCircleOutlineRounded from "@mui/icons-material/RemoveCircleOutlineRounded";
import ScheduleRounded from "@mui/icons-material/ScheduleRounded";
import SpeakerNotesOutlined from "@mui/icons-material/SpeakerNotesOutlined";
import MedicationOutlined from "@mui/icons-material/MedicationOutlined";
import { FEATURED_PAIRS } from "../format";
import type { CohortResponse } from "../types";
import { DecisionFlow, Matrix2x3 } from "./Matrix2x3";

interface Props {
  cohort: CohortResponse;
  browse: (group?: string) => void;
  matrix: boolean;
  onMatrix: (show: boolean) => void;
}

export function CompareView({cohort, browse, matrix, onMatrix}: Props) {
  const totals = [
    {label:"Added by notes", key:"added_by_notes", Icon:AddCircleOutlineRounded, color:"Match"},
    {label:"Removed by notes", key:"removed_by_notes", Icon:RemoveCircleOutlineRounded, color:"Exclude"},
    {label:"Sent to review", key:"review", Icon:ScheduleRounded, color:"Review"},
  ];

  return (
    <>
      <section className="panel comparison" aria-labelledby="chart-title">
        <div className="row chart-head">
          <h2 id="chart-title">Who qualifies for the cohort?</h2>
          <div className="switcher" role="group" aria-label="Comparison view">
            <button aria-pressed={!matrix} onClick={() => onMatrix(false)}><AccountTreeOutlined fontSize="inherit" />Flow</button>
            <button aria-pressed={matrix} onClick={() => onMatrix(true)}><GridViewRounded fontSize="inherit" />Matrix</button>
          </div>
        </div>
        {matrix ? <Matrix2x3 cohort={cohort} browse={browse} /> : <DecisionFlow cohort={cohort} browse={browse} />}
        <div className="breakdown">
          {totals.map(({label, key, Icon, color}) => {
            const count = key === "review" ? cohort.chart_counts.Review : cohort.matrix.find(cell => cell.key === key)?.count;
            return <button className={"jump " + color} key={key} onClick={() => browse(key)} disabled={!count}>
              <Icon fontSize="small" /><b>{count}</b>{label}<ChevronRightRounded fontSize="small" />
            </button>;
          })}
          <button className="btn primary" onClick={() => browse()}>View all records <ArrowForwardRounded fontSize="small" /></button>
        </div>
      </section>
      <section aria-labelledby="examples-title" className="examples">
        <h2 id="examples-title">Example comparisons</h2>
        <div className="pair-grid">
          {FEATURED_PAIRS.map(({title, summary, primaryId, secondaryId}, i) => {
            const Icon = i ? MedicationOutlined : SpeakerNotesOutlined;
            return <a className="panel example" key={primaryId} href={`#inspector/${primaryId}/${secondaryId}`}>
              <span className="example-icon"><Icon /></span>
              <div><h3>{title}</h3><p>{summary}</p></div>
              <ChevronRightRounded />
            </a>;
          })}
        </div>
      </section>
    </>
  );
}
