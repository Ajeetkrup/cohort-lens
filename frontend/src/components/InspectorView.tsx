import { Autocomplete, TextField } from "@mui/material";
import ArrowBackRounded from "@mui/icons-material/ArrowBackRounded";
import CompareArrowsRounded from "@mui/icons-material/CompareArrowsRounded";
import CloseRounded from "@mui/icons-material/CloseRounded";
import type { CohortResponse } from "../types";
import { RecordPane } from "./RecordPane";

interface Props {
  cohort: CohortResponse;
  primary?: string;
  secondary?: string;
  back: string;
}

export function InspectorView({cohort, primary, secondary, back}: Props) {
  const {records} = cohort;
  const first = records.find(r => r.patient_id === primary) || records[0];
  const others = records.filter(r => r !== first);
  const other = others.find(r => r.patient_id === secondary) || others[0];
  const pair = secondary && other;
  const path = "#inspector/" + first.patient_id;
  return (
    <>
      <div className="row inspect-tools">
        <a className="link" href={back}><ArrowBackRounded fontSize="small" /> Records</a>
        <a className="btn" href={pair ? path : path + "/" + other.patient_id}>
          {pair ? <><CloseRounded fontSize="small"/>Single record</> : <><CompareArrowsRounded fontSize="small" />Compare records</>}
        </a>
      </div>
      <div className={"panes" + (pair ? " paired" : "")}>
        {(pair ? [first,other] : [first]).map((record, index) =>
          <section className="panel record" key={index} aria-label={record.full_name}>
            <div className="picker">
              <Autocomplete
                size="small" disableClearable autoHighlight
                options={records.filter(r => !pair || r !== (index ? first : other))}
                value={record}
                isOptionEqualToValue={(a,b) => a.patient_id === b.patient_id}
                getOptionLabel={r => r.full_name + " · " + r.patient_id}
                filterOptions={(options, state) => options.filter(r =>
                  [r.full_name,r.patient_id,r.scenario_hint].some(s => s?.toLowerCase().includes(state.inputValue.toLowerCase().trim())))}
                renderOption={({key, ...props}, r) => <li key={key} {...props}>
                  <div>{r.full_name} · {r.patient_id}<small>{r.scenario_hint}</small></div>
                </li>}
                renderInput={params => <TextField {...params} label={pair ? (index ? "Record B" : "Record A") : "Patient record"} />}
                onChange={(_,r) => {
                  location.hash = index ? path + "/" + r.patient_id :
                    "#inspector/" + r.patient_id + (pair ? "/" + other.patient_id : "");
                }}
              />
              <span>{record.age} years · {record.gender}</span>
            </div>
            <RecordPane summary={record} bsa={cohort.bsa_cutoff} review={cohort.review_enabled}
              key={record.patient_id + "-" + cohort.bsa_cutoff + "-" + cohort.review_enabled} />
          </section>
        )}
      </div>
    </>
  );
}
