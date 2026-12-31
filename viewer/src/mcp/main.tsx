import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import "../styles/base.css";
import "../styles/layout.css";
import "../styles/viewer.css";
import "../styles/player.css";
import "../styles/blocks.css";
import "./mcp.css";
import { McpApp } from "./McpApp";

const root = document.getElementById("root");
if (root === null) {
  throw new Error("Root element not found");
}

createRoot(root).render(
  <StrictMode>
    <McpApp />
  </StrictMode>,
);
