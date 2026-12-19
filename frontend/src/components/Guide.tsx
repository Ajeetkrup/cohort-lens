import { useState } from "react";
import { Dialog } from "@mui/material";
import CloseRounded from "@mui/icons-material/CloseRounded";
import ArrowForwardRounded from "@mui/icons-material/ArrowForwardRounded";
import DescriptionOutlined from "@mui/icons-material/DescriptionOutlined";
import { StatusBadge } from "./StatusBadge";

const steps = [
  {
    title: "Who qualifies for the cohort?",
    copy: "A cohort is a group of patients who meet the same rules. We screen 60 synthetic records using diagnosis codes and prescription fills, then check whether the notes change each decision.",
    visual: <div className="guide-path">
      <span>Codes & fills</span><ArrowForwardRounded fontSize="small" />
      <span>Read notes</span><ArrowForwardRounded fontSize="small" />
      <div><StatusBadge value="Match" /><StatusBadge value="Review" /><StatusBadge value="Exclude" /></div>
    </div>,
  },
  {
    title: "What makes a match?",
    copy: "All four criteria must pass. One failure excludes the record. If nothing fails but evidence is missing or unclear, the default setting sends the record to a reviewer.",
    visual: <ul className="guide-criteria">
      <li>Active plaque psoriasis</li>
      <li>At least 10% of skin affected by default</li>
      <li>A previous topical treatment failed</li>
      <li>No prior biologic use</li>
    </ul>,
  },
  {
    title: "What do the notes change?",
    copy: "Both patients matched on codes and fills. At the default 10% threshold, one note rules out the diagnosis. The other leaves it uncertain, so a person needs to review the chart.",
    visual: <div className="guide-quotes">
      <div>“Plaque psoriasis was ruled out.” <StatusBadge value="Exclude" /></div>
      <div>“Plaque psoriasis cannot be ruled out.” <StatusBadge value="Review" /></div>
    </div>,
  },
  {
    title: "Trace a decision to its source",
    copy: "Wider flows in Compare represent more patients. Select a flow, open a record, then choose a criterion in Inspector. You’ll see the evidence or a warning about missing or conflicting information.",
    visual: <div className="guide-note">
      <strong><DescriptionOutlined fontSize="small" /> Dermatology note</strong>
      <p>Biopsy confirmed nummular dermatitis on the lower legs. <mark>Plaque psoriasis</mark> was ruled out.</p>
    </div>,
  },
  {
    title: "Try a different rule",
    copy: "Use the BSA control to change the minimum affected body surface area or turn review off. Strict binary excludes unresolved cases. Evaluation checks all three methods against reference decisions.",
    visual: <div className="guide-quotes">
      <div>With review <StatusBadge value="Review" /></div>
      <div>Strict binary <StatusBadge value="Exclude" /></div>
    </div>,
  },
];

export function Guide({onClose}: {onClose: () => void}) {
  const [index, setIndex] = useState(0);
  const step = steps[index];
  return (
    <Dialog open onClose={onClose} aria-labelledby="guide-title"
      slotProps={{paper:{className:"guide-dialog"}}}>
      <div className="row">
        <strong>Quick guide · {index + 1} of {steps.length}</strong>
        <button className="icon-button" aria-label="Close guide" onClick={onClose}><CloseRounded /></button>
      </div>
      <div className="guide-visual">{step.visual}</div>
      <div aria-live="polite"><h2 id="guide-title">{step.title}</h2><p>{step.copy}</p></div>
      <div className="row">
        {index ? <button className="link" onClick={() => setIndex(index - 1)}>Back</button> :
          <button className="link" onClick={onClose}>Skip tour</button>}
        {index === steps.length - 1 ?
          <div className="guide-end"><a className="btn" onClick={onClose} href="#inspector/PAT-DEV-001/PAT-DEV-002">See example</a>
            <button className="btn primary" onClick={onClose}>Finish</button></div> :
          <button className="btn primary" onClick={() => setIndex(index + 1)}>Next <ArrowForwardRounded fontSize="small" /></button>}
      </div>
    </Dialog>
  );
}
