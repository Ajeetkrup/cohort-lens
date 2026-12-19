import CheckCircleOutlineRounded from "@mui/icons-material/CheckCircleOutlineRounded";
import HighlightOffRounded from "@mui/icons-material/HighlightOffRounded";
import AccessTimeRounded from "@mui/icons-material/AccessTimeRounded";
import type { CriterionStatus, Decision } from "../types";

export function StatusBadge({ value }: { value: Decision | CriterionStatus }) {
  const Icon = value === "Review" || value === "Unresolved" ? AccessTimeRounded :
    value === "Passed" || value === "Match" ? CheckCircleOutlineRounded : HighlightOffRounded;
  return <span className={"badge " + value}><Icon fontSize="inherit" />{value}</span>;
}
