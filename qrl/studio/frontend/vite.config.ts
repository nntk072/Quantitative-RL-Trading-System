import { createHash } from "node:crypto";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

const bundleVersion = "5.0.0";

function studioBundleManifest(): Plugin {
  return {
    name: "studio-bundle-manifest",
    enforce: "post",
    generateBundle(_, bundle) {
      const files: Record<string, string> = {};
      for (const [name, item] of Object.entries(bundle)) {
        const bytes = item.type === "chunk" ? item.code : item.source;
        files[name] = createHash("sha256").update(bytes).digest("hex");
      }
      this.emitFile({
        type: "asset", fileName: "bundle-manifest.json",
        source: JSON.stringify({ schema: 1, version: bundleVersion, files }, null, 2),
      });
    },
  };
}

function chartWidgetLifecycle(): Plugin {
  return {
    name: "chart-widget-lifecycle",
    enforce: "pre",
    transform(code, id) {
      if (!id.split("?")[0].endsWith("/@klinecharts/pro/dist/klinecharts-pro.js")) return;
      // The pinned Pro constructor discards Solid's disposer. Retain it so
      // switching charts releases the component's listeners and chart instance.
      const anchor = "    H5(() => d(Dl, {";
      if (code.split(anchor).length !== 2) throw new Error("Unsupported KLineChartPro lifecycle");
      const chartRef = "  e.ref({\n    setTheme: o,";
      if (code.split(chartRef).length !== 2) throw new Error("Unsupported KLineChartPro chart access");
      return { code: code.replace(anchor, "    this.__qrlDispose = H5(() => d(Dl, {")
        .replace(chartRef, "  e.ref({\n    getChart: () => n,\n    setTheme: o,"), map: null };
    },
  };
}

export default defineConfig({
  plugins: [react(), chartWidgetLifecycle(), studioBundleManifest()],
  optimizeDeps: { exclude: ["@klinecharts/pro"] },
  base: "/",
  build: {
    outDir: "../static/dist",
    emptyOutDir: true,
    sourcemap: false,
    chunkSizeWarningLimit: 1800,
  },
});
