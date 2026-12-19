import { createTheme } from "@mui/material/styles";

export const TOKENS = {
  canvas: "#f6f8fc",
  surface: "#fff",
  surfaceSubtle: "#f5f7fb",
  ink: "#172340",
  inkMuted: "#5b6881",
  border: "#e0e5ef",
  match: { fg: "#08725e", bg: "#e5f8f1", bar: "#18a485" },
  exclude: { fg: "#495c7a", bg: "#edf1f8", bar: "#8496b5" },
  review: { fg: "#925607", bg: "#fff3d8", bar: "#eca333" },
  accent: { fg: "#484bcb", bg: "#efefff" },
  error: { fg: "#af3643", bg: "#fff0f2" },
} as const;

export const TABULAR_SX = { fontVariantNumeric: "tabular-nums" } as const;

export const theme = createTheme({
  typography: {
    fontFamily: '"IBM Plex Sans", "Segoe UI", sans-serif',
    fontSize: 14,
    button: { textTransform: "none", fontWeight: 600 },
  },
  palette: {
    primary: { main: TOKENS.accent.fg },
    background: { default: TOKENS.canvas, paper: TOKENS.surface },
    text: { primary: TOKENS.ink, secondary: TOKENS.inkMuted },
    divider: TOKENS.border,
  },
  shape: { borderRadius: 10 },
  components: {
    MuiCssBaseline: {
      styleOverrides: {
        ":root": {
          "--ink": TOKENS.ink, "--muted": TOKENS.inkMuted, "--line": TOKENS.border,
          "--accent": TOKENS.accent.fg, "--tint": TOKENS.accent.bg,
          "--green": TOKENS.match.fg, "--mint": TOKENS.match.bg,
          "--amber": TOKENS.review.fg, "--honey": TOKENS.review.bg,
          "--red": TOKENS.error.fg, "--rose": TOKENS.error.bg,
          "--slate": TOKENS.exclude.fg, "--mist": TOKENS.exclude.bg,
        },
        body: { fontSize: 15, fontVariantNumeric: "tabular-nums" },
      },
    },
    MuiOutlinedInput: {
      styleOverrides: {
        root: { backgroundColor: "#fff", fontSize: 14, borderRadius: 8 },
        notchedOutline: { borderColor: "#cdd5e3" },
      },
    },
    MuiTooltip: { defaultProps: { arrow: true, enterDelay: 250 }, styleOverrides: {
      tooltip: { fontSize: 13, padding: "6px 10px", background: TOKENS.ink },
      arrow: { color: TOKENS.ink },
    } },
    MuiPaper: {defaultProps: {elevation: 0}},
    MuiAlert: {styleOverrides:{root:{alignItems:"center"}}},
  },
});
