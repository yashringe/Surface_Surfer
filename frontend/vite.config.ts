import { Agent } from "node:http";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        // Without an agent the proxy asks the backend to close each connection, and uvicorn on
        // Windows then cuts off the end of large replies (a curved surface's grid is ~0.7 MB),
        // so the page waits forever. Keeping connections open avoids that.
        agent: new Agent({ keepAlive: true }),
      },
    },
  },
});
