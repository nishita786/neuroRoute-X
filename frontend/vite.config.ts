import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The dashboard is served by the existing stdlib Python server in production.
// In development Vite proxies only the local /api routes to that server.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: false,
    proxy: {
      "/api": "http://127.0.0.1:8000",
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    target: "es2022",
  },
});
