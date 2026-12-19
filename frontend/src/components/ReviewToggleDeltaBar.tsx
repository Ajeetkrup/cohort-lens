import { formatPercent, signed } from "../format";
import type { ReviewToggleDelta } from "../types";

interface Props {
  delta: ReviewToggleDelta;
  onChanged: () => void;
}

export function Impact({delta, onChanged}: Props) {
  return <div className="impact">
    <strong>Strict binary impact</strong>
    <p>Matches stay at {delta.match_count_strict_binary}. Precision ({formatPercent(delta.match_precision_with_review)}) and recall ({formatPercent(delta.match_recall_with_review)}) stay the same.</p>
    <dl>
      <dt>Records sent to review</dt><dd>{delta.changed_count} → 0</dd>
      <dt>Change in false exclusions</dt><dd>{signed(delta.false_exclusions_delta)}</dd>
      <dt>Extra reference reviews excluded</dt><dd>{signed(delta.forced_exclusions_of_gold_review_delta)}</dd>
    </dl>
    <button className="link" onClick={onChanged}>View {delta.changed_count} affected records</button>
  </div>;
}

export function ReviewToggleDeltaBar({delta, onChanged, onRestore}: Props & {onRestore: () => void}) {
  return <div className="binary-bar">
    <span>Strict binary excludes <button className="link" onClick={onChanged}>{delta.changed_count} records</button> that would go to review. Matches stay at {delta.match_count_strict_binary}.</span>
    <button className="link" onClick={onRestore}>Turn review on</button>
  </div>;
}
