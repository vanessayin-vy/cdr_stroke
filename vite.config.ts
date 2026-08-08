import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The model card is ~175 KB of JSON. Vite inlines imported JSON into the
// bundle, which is what we want here: one copy of the model, shipped with the
// code, impossible to get out of sync with the parity test. The 500-byte
// warning threshold would otherwise nag on every build.
export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 1200 },
});
