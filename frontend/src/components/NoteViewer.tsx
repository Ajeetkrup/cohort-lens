import type { RefObject } from "react";
import { Tooltip } from "@mui/material";
import { CRITERIA, dateLabel, formatFindingValue, formatPercent, formatSpanType } from "../format";
import type { CriterionKey, CriterionResult, EvidenceFinding, ParsedNote, RecordDetail } from "../types";

// Array.from indexes Unicode code points just like Python str. JavaScript
// string.slice would shift offsets following a non-BMP character.
export function verifiedFindings(record: RecordDetail) {
  const texts = new Map(record.notes.map(note => [note.id, Array.from(note.text)]));
  return record.findings.filter(f => {
    const chars = texts.get(f.source_id);
    return chars && f.verified && Number.isInteger(f.char_start) && Number.isInteger(f.char_end) &&
      f.char_start >= 0 && f.char_end > f.char_start && f.char_end <= chars.length &&
      chars.slice(f.char_start, f.char_end).join("") === f.exact_quote;
  });
}

// Show the surrounding sentence up front when two panes push the full
// note below the fold. The marked span itself always uses the API offsets.
export function quoteContext(notes: ParsedNote[], findings: EvidenceFinding[], selected: CriterionResult) {
  const finding = findings.find(f => selected.cited_finding_ids.includes(f.finding_id));
  if (!finding) return null;
  const note = notes.find(n => n.id === finding.source_id);
  if (!note) return null;
  const chars = Array.from(note.text);
  const before = chars.slice(0, finding.char_start).join("").split(/(?<=[.!?])\s+|\n/).at(-1) ?? "";
  const after = chars.slice(finding.char_end).join("").split(/(?<=[.!?])\s+|\n/)[0];
  const sentence = (before + finding.exact_quote + after).trim();
  return sentence.length <= 180 ? sentence : finding.exact_quote;
}

interface Props {
  findings: EvidenceFinding[];
  selected: CriterionResult;
  onSelect: (key: CriterionKey) => void;
}

function segments(note: ParsedNote, findings: EvidenceFinding[], cited: string[]) {
  const chars = Array.from(note.text);
  const spans = findings.filter(f => f.source_id === note.id);
  const points = new Set([0, chars.length, ...spans.flatMap(f => [f.char_start, f.char_end])]);
  const bounds = [...points].sort((a,b) => a-b);
  return bounds.slice(1).map((end,i) => {
    const start = bounds[i];
    const covering = spans.filter(f => f.char_start <= start && f.char_end >= end);
    const active = covering.find(f => cited.includes(f.finding_id));
    return { start, text: chars.slice(start,end).join(""), span: active || covering[0], active: !!active };
  });
}

export function NoteViewer({notes, findings, selected, onSelect, sectionRef}: Props & {notes: ParsedNote[]; sectionRef?: RefObject<HTMLDivElement | null>}) {
  return (
    <div className="notes" ref={sectionRef} tabIndex={-1}>
      <h2>Dermatology notes</h2>
      {notes.map(note => (
        <article key={note.id}>
          <div className="note-title">
            <strong>{note.title}</strong>
            <span>{dateLabel(note.date)}{note.is_latest ? " · Latest" : ""}</span>
          </div>
          <small>{note.author}</small>
          <div className="note-content">
            {segments(note,findings,selected.cited_finding_ids).map(({text,span,active,start}) =>
              !span ? text :
                <Tooltip key={start} title={<>
                  <strong>{CRITERIA[span.criterion]}</strong><br/>
                  {span.subject} · {span.assertion} · {formatPercent(span.confidence)} confidence<br/>
                  Characters {span.char_start}–{span.char_end}
                </>}>
                  <span role="button" tabIndex={0} className={active ? "highlight" : ""}
                    onClick={() => onSelect(span.criterion)}
                    onKeyDown={event => {
                      if (event.key === " " || event.key === "Enter") {
                        event.preventDefault();
                        onSelect(span.criterion);
                      }
                    }}>
                    {text}
                  </span>
                </Tooltip>
            )}
          </div>
        </article>
      ))}
    </div>
  );
}

export function RawFindings({findings, selected, onSelect}: Props) {
  return (
    <div className="scroll">
      <table className="data-table">
        <thead><tr><th>Exact quote</th><th>Source and offsets</th><th>Span type</th><th>Subject</th><th>Assertion</th><th>Confidence</th><th>Value</th></tr></thead>
        <tbody>{findings.map(f => <tr key={f.finding_id}
          className={selected.cited_finding_ids.includes(f.finding_id) ? "related" : ""}>
          <td><button className="link" onClick={() => onSelect(f.criterion)}>{f.exact_quote}</button></td>
          <td><small>{f.source_id}</small>{f.source_date} <code>[{f.char_start}, {f.char_end})</code></td>
          <td>{formatSpanType(f.span_type)}</td><td>{f.subject}</td><td>{f.assertion}</td>
          <td>{formatPercent(f.confidence,2)}</td><td>{formatFindingValue(f.value_min,f.value_max,f.unit)}</td>
        </tr>)}</tbody>
      </table>
    </div>
  );
}
