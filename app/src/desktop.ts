import { getCurrentWindow } from "@tauri-apps/api/window";
import { openUrl } from "@tauri-apps/plugin-opener";

const inTauri = "__TAURI_INTERNALS__" in window;

/** Desktop behaviour the webview lacks: show the window once painted, open web links in the browser. */
export function desktopDefaults() {
  if (!inTauri) return;
  // The window starts hidden (tauri.conf.json) so there is no white flash before the first paint.
  requestAnimationFrame(() => requestAnimationFrame(() => void getCurrentWindow().show()));
  document.addEventListener("click", (e) => {
    const a = (e.target as HTMLElement).closest("a[href]") as HTMLAnchorElement | null;
    if (a && /^https?:/.test(a.href)) {
      e.preventDefault();
      void openUrl(a.href);
    }
  });
}
