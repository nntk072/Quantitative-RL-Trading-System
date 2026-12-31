import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@klinecharts/pro/dist/klinecharts-pro.css";
import "flexlayout-react/style/dark.css";
import "./styles.css";
import { installTelemetryHooks } from "./api";
import { App } from "./App";

installTelemetryHooks();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
