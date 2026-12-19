import { useState } from "react";
import { Tooltip } from "@mui/material";
import { TOKENS } from "../theme";
import { formatPercent } from "../format";
import type { CohortResponse, Decision, MatrixCell } from "../types";

interface ChartProps {
  cohort: CohortResponse;
  browse: (group: string) => void;
}

const sources = ["Match", "Exclude"] as const;
const targets = ["Match", "Review", "Exclude"] as const;
const colors = { Match: TOKENS.match.bar, Review: TOKENS.review.bar, Exclude: TOKENS.exclude.bar };
const height = 264;

function makeNodes(totals: Partial<Record<Decision, number>>, scale: number) {
  const visible = targets.filter(key => totals[key]);
  const occupied = visible.reduce((sum,key) => sum + totals[key]! * scale, 0);
  const spacing = (height - occupied) / Math.max(1, visible.length - 1);
  let y = visible.length > 1 ? 0 : (height - occupied) / 2;
  return visible.map(key => {
    const size = totals[key]! * scale;
    const node = {key, size, y, count: totals[key]!};
    y += size + spacing;
    return node;
  });
}

// Both edges use the same pixels per patient. Stack ribbons in opposite-edge
// order so intersections only occur when the ordering actually changes.
function layout(cohort: CohortResponse) {
  // Leave room for a label when just a few records reach an outcome.
  const gap = Math.min(cohort.chart_counts.Match, cohort.chart_counts.Review || Infinity) < 9 ? 48 : 22;
  const scale = (height - gap * (cohort.review_enabled ? 2 : 1)) / cohort.total_count;
  const left = makeNodes(cohort.structured_counts, scale);
  const right = makeNodes(cohort.chart_counts, scale);
  const to = right.map(r => r.y);
  const paths: { cell: MatrixCell; d: string }[] = [];
  for (const source of left) {
    let from = source.y;
    right.forEach((target,i) => {
      const cell = cohort.matrix.find(c => c.structured === source.key && c.chart === target.key);
      if (!cell?.count) return;
      const size = cell.count * scale;
      const d = `M0 ${from} C380 ${from},420 ${to[i]},800 ${to[i]}
        V${to[i]+size} C420 ${to[i]+size},380 ${from+size},0 ${from+size} Z`;
      paths.push({cell,d});
      from += size;
      to[i] += size;
    });
  }
  return {left, right, paths};
}

export function DecisionFlow({cohort, browse}: ChartProps) {
  const { left, right, paths } = layout(cohort);
  const [hover, setHover] = useState<MatrixCell | null>(null);
  const edge = (nodes: typeof left, side: "left" | "right") => (
    <div className={"edge " + side}>
      {nodes.map(({key, y, count, size}) => {
        const group = side === "left" ? "screen-" + key : key.toLowerCase();
        return <button key={key} className={"node " + key + (size < 40 ? " small-node" : "")} onClick={() => browse(group)}
          aria-label={`${side === "left" ? "Codes and fills" : "Chart"} ${key}, ${count} records`}
          style={{top: y / height * 100 + "%", height:size / height * 100 + "%", borderColor:colors[key]}}>
          <span>{key}</span><b>{count}</b>
        </button>;
      })}
    </div>
  );
  return (
    <div className="flow">
      <div className="axis">
        <strong>Codes &amp; fills only</strong>
        <span aria-live="polite">{hover ? `${hover.count} records · ${hover.label}` : "Select a flow to view records"}</span>
        <strong>With chart notes</strong>
      </div>
      <div className="flow-plot">
        {edge(left,"left")}
        <svg viewBox={`0 0 800 ${height}`} preserveAspectRatio="none" role="group" aria-label="Decision changes">
          <defs>
            {paths.map(({cell}) => (
              <linearGradient key={cell.key} id={cell.key}>
                <stop offset="0%" stopColor={colors[cell.structured]} />
                <stop offset="100%" stopColor={colors[cell.chart]} />
              </linearGradient>
            ))}
          </defs>
          {paths.map(({cell,d}) => (
            <path key={cell.key} role="button" tabIndex={0} d={d}
              fill={`url(#${cell.key})`} stroke="white" strokeWidth={cell.count <= 2 ? 0 : 1.4} vectorEffect="non-scaling-stroke"
              fillOpacity={hover ? (hover.key === cell.key ? .8 : .12) : .4}
              aria-label={`${cell.label}, ${cell.count} records`}
              onFocus={() => setHover(cell)} onBlur={() => setHover(null)}
              onMouseEnter={() => setHover(cell)} onMouseLeave={() => setHover(null)}
              onClick={() => browse(cell.key)}
              onKeyDown={event => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  browse(cell.key);
                }
              }}>
              <title>{cell.label} · {cell.count} records ({formatPercent(cell.share)})</title>
            </path>
          ))}
        </svg>
        {edge(right,"right")}
      </div>
    </div>
  );
}

export function Matrix2x3({cohort,browse}: ChartProps) {
  return (
    <div className="matrix">
      <p>Each row shows the original screening result. Select a count to see the records.</p>
      <table aria-label="Structured screen by chart decision">
        <thead><tr><th>Codes &amp; fills</th>{targets.map(d => <th key={d}>Chart<br/>{d}</th>)}<th>Total</th></tr></thead>
        <tbody>
          {sources.map(source => <tr key={source}>
            <th scope="row">{source}</th>
            {targets.map(target => {
              const cell = cohort.matrix.find(c => c.structured === source && c.chart === target)!;
              return <td key={target}>
                <Tooltip title={cell.label + " · " + formatPercent(cell.share)}>
                  <button className={target} onClick={() => browse(cell.key)} aria-label={cell.label + ", " + cell.count + " records"}>
                    <strong>{cell.count}</strong><span>{cell.label}</span>
                  </button>
                </Tooltip>
              </td>;
            })}
            <td>{cohort.structured_counts[source]}</td>
          </tr>)}
        </tbody>
        <tfoot><tr><th>Total</th>{targets.map(d => <td key={d}>{cohort.chart_counts[d]}</td>)}<td>{cohort.total_count}</td></tr></tfoot>
      </table>
    </div>
  );
}
