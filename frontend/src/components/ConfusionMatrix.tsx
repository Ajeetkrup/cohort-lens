import { Box, Paper, Stack, Typography } from "@mui/material";
import { TABULAR_SX, TOKENS } from "../theme";
import { formatDecision } from "../format";
import type { ModeMetrics } from "../types";

interface ConfusionMatrixProps {
  metrics: ModeMetrics;
  total: number;
}

const DEFAULT_LABELS = ["Match", "Exclude", "Review"];

function getMatrixCellColors(
  rowIdx: number,
  colIdx: number,
  value: number,
  total: number,
) {
  if (value === 0) {
    return {
      bg: rowIdx === colIdx ? "#F8FAFC" : TOKENS.surface,
      color: TOKENS.inkMuted,
      fontWeight: 400,
    };
  }
  const intensity = total > 0 ? Math.min(1, value / total) : 0;
  if (rowIdx === colIdx) {
    return {
      bg: intensity > 0.25 ? "#D1FAE5" : TOKENS.match.bg,
      color: TOKENS.match.fg,
      fontWeight: 700,
    };
  }
  // False match (col 0) or false exclusion of gold Match (row 0, col 1)
  if (colIdx === 0 || (rowIdx === 0 && colIdx === 1)) {
    return {
      bg: intensity > 0.12 ? "#FEE4E2" : TOKENS.error.bg,
      color: TOKENS.error.fg,
      fontWeight: 700,
    };
  }
  // Review-involved off-diagonal (deferred gold Match/Exclude or forced exclusion of gold Review)
  return {
    bg: intensity > 0.15 ? "#FEF3C7" : TOKENS.review.bg,
    color: TOKENS.review.fg,
    fontWeight: 600,
  };
}

export function ConfusionMatrix({ metrics, total }: ConfusionMatrixProps) {
  const labels =
    metrics.confusion_labels && metrics.confusion_labels.length === 3
      ? metrics.confusion_labels
      : DEFAULT_LABELS;
  const matrix = metrics.confusion_matrix;

  const shortTitle =
    metrics.mode === "structured_screen"
      ? "Codes & fills"
      : metrics.mode === "chart_strict_binary"
        ? "Strict binary"
        : "With review";

  return (
    <Paper
      variant="outlined"
      sx={{ p: 1.5, backgroundColor: TOKENS.surface, minWidth: 0 }}
    >
      <Stack
        direction="row"
        alignItems="baseline"
        justifyContent="space-between"
        spacing={1}
        sx={{ mb: 1 }}
      >
        <Typography
          sx={{ fontSize: "0.8125rem", fontWeight: 600, color: TOKENS.ink }}
        >
          {shortTitle}
        </Typography>
        <Typography sx={{ ...TABULAR_SX, fontSize: "0.7rem", color: TOKENS.inkMuted }}>
          n = {total}
        </Typography>
      </Stack>

      <Typography
        sx={{
          fontSize: "0.8125rem",
          color: TOKENS.inkMuted,
          textAlign: "right",
          mb: 0.4,
        }}
      >
        Predicted columns →
      </Typography>

      <Box
        component="table"
        aria-label={`${shortTitle} 3 by 3 confusion matrix`}
        sx={{
          width: "100%",
          borderCollapse: "collapse",
          tableLayout: "fixed",
          "& th, & td": {
            border: `1px solid ${TOKENS.border}`,
            p: "6px 4px",
            textAlign: "center",
            fontSize: "0.8125rem",
            lineHeight: 1.25,
          },
        }}
      >
        <thead>
          <tr>
            <Box
              component="th"
              sx={{
                backgroundColor: TOKENS.surfaceSubtle,
                color: TOKENS.inkMuted,
                fontWeight: 500,
                textAlign: "left !important",
                px: "6px !important",
                width: "30%",
                fontSize: "0.8125rem !important",
              }}
            >
              Ref ↓
            </Box>
            {labels.map((label) => (
              <Box
                key={label}
                component="th"
                sx={{
                  backgroundColor: TOKENS.surfaceSubtle,
                  color: TOKENS.inkMuted,
                  fontWeight: 600,
                  wordBreak: "break-word",
                }}
              >
                {formatDecision(label)}
              </Box>
            ))}
          </tr>
        </thead>
        <tbody>
          {labels.map((rowLabel, rowIdx) => (
            <tr key={rowLabel}>
              <Box
                component="th"
                scope="row"
                sx={{
                  backgroundColor: TOKENS.surfaceSubtle,
                  color: TOKENS.inkMuted,
                  fontWeight: 600,
                  textAlign: "left !important",
                  px: "6px !important",
                  wordBreak: "break-word",
                }}
              >
                {formatDecision(rowLabel)}
              </Box>
              {labels.map((colLabel, colIdx) => {
                const value = matrix?.[rowIdx]?.[colIdx] ?? 0;
                const colors = getMatrixCellColors(rowIdx, colIdx, value, total);
                return (
                  <Box
                    key={`${rowLabel}-${colLabel}`}
                    component="td"
                    aria-label={`Reference ${formatDecision(rowLabel)}, predicted ${formatDecision(colLabel)}: ${value}`}
                    sx={{
                      ...TABULAR_SX,
                      backgroundColor: colors.bg,
                      color: colors.color,
                      fontWeight: colors.fontWeight,
                      fontSize: "0.8125rem !important",
                    }}
                  >
                    {value}
                  </Box>
                );
              })}
            </tr>
          ))}
        </tbody>
      </Box>
    </Paper>
  );
}
