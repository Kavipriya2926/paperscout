import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the backend runs on :8000; Vite forwards /api to it,
// so the browser only ever talks to one origin.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": process.env.VITE_API_TARGET ?? "http://localhost:8000" },
  },
});
