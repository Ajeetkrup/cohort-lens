import SearchRounded from "@mui/icons-material/SearchRounded";
import ChevronRightRounded from "@mui/icons-material/ChevronRightRounded";
import ChevronLeftRounded from "@mui/icons-material/ChevronLeftRounded";
import CompareArrowsRounded from "@mui/icons-material/CompareArrowsRounded";
import { TableSortLabel, Tooltip } from "@mui/material";
import { CRITERIA } from "../format";
import type { CohortRecordSummary, CohortResponse } from "../types";
import { StatusBadge } from "./StatusBadge";

const columns = {
  patient_id: "Patient",
  bsa: "Current BSA",
  structured_decision: "Codes & fills",
  chart_decision: "With notes",
  compare_cell: "Decision change",
};

type Sort = keyof typeof columns;
interface ListState { search: string; sort: Sort; desc: boolean; page: number }
export const defaultList: ListState = { search:"", sort:"patient_id", desc:false, page:0 };
const size = 10;

function order(a: CohortRecordSummary, b: CohortRecordSummary, sort: Sort) {
  if (sort === "bsa") return (parseFloat(a.latest_bsa_display ?? "-1") || 0) - (parseFloat(b.latest_bsa_display ?? "-1") || 0);
  if (sort === "compare_cell") return a.compare_cell_label.localeCompare(b.compare_cell_label);
  return a[sort].localeCompare(b[sort]);
}

const filters: Record<string, string> = {
  match:"Chart matches", review:"Sent to review", exclude:"Chart exclusions",
  "screen-Match":"Screen matches", "screen-Exclude":"Screen exclusions",
  changed:"Affected by review mode",
};

interface Props {
  cohort: CohortResponse;
  group: string;
  list: ListState;
  update: (list: ListState) => void;
  browse: (group: string) => void;
}

export function RecordsView({ cohort, group, list, update, browse }: Props) {
  const {search, sort, desc} = list;
  const needle = search.trim().toLowerCase();
  const cell = cohort.matrix.find(c => c.key === group);
  const affected = group === "changed";
  const rows = cohort.records.filter(r => {
    if (cell && r.compare_cell !== cell.key) return false;
    if (affected && !r.changed_by_review_toggle) return false;
    if (["review","match","exclude"].includes(group) && r.chart_decision.toLowerCase() !== group) return false;
    if (group.startsWith("screen-") && group !== "screen-" + r.structured_decision) return false;
    return !needle || [r.full_name, r.patient_id, r.scenario_hint, r.compare_cell_label, ...r.primary_codes,
      ...r.toggle_trigger_criteria.map(k => CRITERIA[k])].some(value => value?.toLowerCase().includes(needle));
  }).sort((a,b) => (desc ? -1 : 1) * order(a,b,sort));
  const page = Math.min(list.page, Math.max(0, Math.ceil(rows.length/size) - 1));
  const start = page * size;
  const go = (next: number) => { update({...list, page:next}); window.scrollTo(0,0); };
  return (
    <section className="panel records">
      <div className="list-tools">
        <label className="search"><SearchRounded fontSize="small"/>
          <input type="search" placeholder="Search name, ID, code or scenario" aria-label="Search records" value={search}
            onChange={e => update({...list, page:0, search:e.target.value})} />
        </label>
        <select aria-label="Filter records" value={group} onChange={e => browse(e.target.value)}>
          <option value="">All records</option>
          <optgroup label="Decisions">
            {Object.entries(filters).map(([k,name]) => <option key={k} value={k}>{name}</option>)}
          </optgroup>
          <optgroup label="Decision changes">
            {cohort.matrix.map(c => <option key={c.key} value={c.key}>{c.label}</option>)}
          </optgroup>
        </select>
        <span role="status">{rows.length} of {cohort.total_count} records</span>
        {(group || search) && <button className="link" onClick={() => browse("")}>Clear filters</button>}
      </div>
      {affected && <p className="affected">These records go to review when review is on. Strict binary excludes them because of the unresolved criteria shown below.</p>}
      <table className="data-table patients" aria-label="Patient records">
        <thead><tr>{(Object.keys(columns) as Sort[]).map(field => (
          <th key={field} aria-sort={sort === field ? (desc ? "descending" : "ascending") : undefined}>
            {affected && field === "compare_cell" ? "Unresolved criteria" :
              <TableSortLabel active={sort === field} direction={sort === field && desc ? "desc" : "asc"}
                onClick={() => update({...list, page:0, sort:field, desc:sort === field ? !desc : field === "bsa"})}>
                {columns[field]}
              </TableSortLabel>}
          </th>
        ))}<th aria-label="Actions" /></tr></thead>
        <tbody>{rows.slice(start,start+size).map(r => {
          const path = "#inspector/" + r.patient_id;
          return <tr key={r.patient_id} onClick={() => {location.hash = path;}}>
            <td><a href={path}>{r.full_name}</a><small>{r.patient_id}</small></td>
            <td>{r.latest_bsa_display ?? "—"}</td>
            <td><StatusBadge value={r.structured_decision} /></td>
            <td><StatusBadge value={r.chart_decision} /></td>
            <td>{affected ? r.toggle_trigger_criteria.map(k => CRITERIA[k]).join(", ") : r.compare_cell_label}
              {affected && <small>Reference decision · {r.gold_decision}</small>}</td>
            <td>
              <Tooltip title="Compare with another record">
                <a className="icon-button" href={path + "/compare"} onClick={e => e.stopPropagation()} aria-label={"Compare " + r.full_name}>
                  <CompareArrowsRounded fontSize="small"/>
                </a>
              </Tooltip>
              <a href={path} aria-label={"Inspect " + r.full_name} className="icon-button"><ChevronRightRounded fontSize="small" /></a>
            </td>
          </tr>;
        })}</tbody>
      </table>
      {rows.length ? <div className="pager">
        {start+1}–{Math.min(rows.length,start+size)} of {rows.length}
        <button className="icon-button" disabled={!page} aria-label="Previous page" onClick={() => go(page-1)}><ChevronLeftRounded /></button>
        <button className="icon-button" disabled={start+size >= rows.length} aria-label="Next page" onClick={() => go(page+1)}><ChevronRightRounded /></button>
      </div> : <div className="empty"><h3>No matching records</h3><button className="link" onClick={() => browse("")}>Show all records</button></div>}
    </section>
  );
}
