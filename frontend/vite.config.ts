import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const API_TARGET = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          mui: ["@mui/material", "@mui/icons-material", "@emotion/react", "@emotion/styled"],
        },
      },
    },
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/health": { target: API_TARGET, changeOrigin: true },
      "/cohort": { target: API_TARGET, changeOrigin: true },
      "/records": { target: API_TARGET, changeOrigin: true },
      "/eval": { target: API_TARGET, changeOrigin: true },
    },
  },
  preview: {
    host: "127.0.0.1",
    port: 4173,
    proxy: {
      "/health": { target: API_TARGET, changeOrigin: true },
      "/cohort": { target: API_TARGET, changeOrigin: true },
      "/records": { target: API_TARGET, changeOrigin: true },
      "/eval": { target: API_TARGET, changeOrigin: true },
    },
  },
});
