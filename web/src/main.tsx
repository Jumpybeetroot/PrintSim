import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { installLocalJobBridge } from "./utils/localJobProgress";
import { IS_STATIC_PAGES, installPagesApiBridge } from "./utils/pagesApiBridge";
import "@fontsource-variable/inter";
import "./styles.css";

installPagesApiBridge();
installLocalJobBridge();

if (IS_STATIC_PAGES && typeof navigator !== "undefined" && "serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    const base = import.meta.env.BASE_URL || "/";
    const swUrl = `${base.endsWith("/") ? base : `${base}/`}sw.js`;
    navigator.serviceWorker.register(swUrl).catch(() => {
      // Service Worker registration is an offline/cache enhancement; ignore failures
    });
  });
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
