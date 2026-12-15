import type React from "react";

/**
 * Keyboard support for a `role="tablist"`: Left/Right move to the neighbouring tab,
 * Home/End to the first/last, and the tab is activated as it receives focus.
 */
export function onTabListKeyDown(e: React.KeyboardEvent<HTMLElement>): void {
  if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
  const tabs = Array.from(e.currentTarget.querySelectorAll<HTMLElement>('[role="tab"]'));
  const current = tabs.indexOf(document.activeElement as HTMLElement);
  if (current < 0) return;
  e.preventDefault();
  const next =
    e.key === "Home"
      ? 0
      : e.key === "End"
        ? tabs.length - 1
        : (current + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
  tabs[next].focus();
  tabs[next].click();
}

/**
 * Steps a 1D selection index (e.g. salient chart peaks or Z-sweep cells) in response to
 * ArrowLeft/ArrowRight/ArrowUp/ArrowDown/Home/End. Returns `null` when the key is unrelated
 * or the list is empty.
 */
export function stepLinearIndex(currentIndex: number, key: string, count: number): number | null {
  if (count <= 0) return null;
  const clamped = Math.max(0, Math.min(count - 1, currentIndex));
  if (key === "Home") return 0;
  if (key === "End") return count - 1;
  if (key === "ArrowRight" || key === "ArrowDown") {
    return (clamped + 1) % count;
  }
  if (key === "ArrowLeft" || key === "ArrowUp") {
    return (clamped - 1 + count) % count;
  }
  return null;
}

/**
 * Steps a 2D grid coordinate (e.g. Workspace FEA heatmap cells) with Arrow keys, Home, and End.
 * Clamps at grid edges so spatial navigation matches visual row/column layout.
 */
export function stepGridIndex(
  row: number,
  col: number,
  rows: number,
  cols: number,
  key: string
): { row: number; col: number } | null {
  if (rows <= 0 || cols <= 0) return null;
  const r = Math.max(0, Math.min(rows - 1, row));
  const c = Math.max(0, Math.min(cols - 1, col));
  if (key === "ArrowLeft") return { row: r, col: Math.max(0, c - 1) };
  if (key === "ArrowRight") return { row: r, col: Math.min(cols - 1, c + 1) };
  if (key === "ArrowUp") return { row: Math.max(0, r - 1), col: c };
  if (key === "ArrowDown") return { row: Math.min(rows - 1, r + 1), col: c };
  if (key === "Home") return { row: 0, col: 0 };
  if (key === "End") return { row: rows - 1, col: cols - 1 };
  return null;
}

const FOCUSABLE_SELECTOR = [
  'a[href]',
  'button:not([disabled])',
  'input:not([disabled]):not([type="hidden"])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  'summary',
  '[tabindex]:not([tabindex="-1"])',
].join(", ");

/**
 * Returns keyboard-focusable elements inside a dialog container in DOM order.
 */
export function getFocusableElements(container: HTMLElement | null): HTMLElement[] {
  if (!container) return [];
  return Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)).filter(
    (el) => !el.hasAttribute("disabled") && el.getAttribute("aria-hidden") !== "true"
      && el.getAttribute("tabindex") !== "-1" && !el.closest("[inert], [hidden]")
      // Responsive dialogs can have a hidden list or article containing buttons.
      && (el.checkVisibility?.({ visibilityProperty: true }) ?? el.getClientRects().length > 0)
  );
}

/**
 * Moves focus into a newly opened dialog (preferring `preferred`, falling back to the
 * first focusable descendant or the dialog container itself).
 */
export function focusDialogOnOpen(
  container: HTMLElement | null,
  preferred?: HTMLElement | null
): HTMLElement | null {
  if (preferred && typeof preferred.focus === "function") {
    preferred.focus();
    return preferred;
  }
  const focusables = getFocusableElements(container);
  if (focusables.length > 0) {
    focusables[0].focus();
    return focusables[0];
  }
  if (container && typeof container.focus === "function") {
    container.focus();
    return container;
  }
  return null;
}

/**
 * Safely returns focus to the opener element when a dialog closes, verifying the element
 * is still attached to the document (when `isConnected` is present).
 */
export function restoreFocusSafely(el: HTMLElement | null): boolean {
  if (!el || typeof el.focus !== "function") return false;
  if ("isConnected" in el && !el.isConnected) return false;
  el.focus();
  return true;
}

/**
 * Traps Tab / Shift+Tab focus within a modal dialog container.
 */
export function trapDialogTabKey(e: KeyboardEvent, container: HTMLElement | null): boolean {
  if (e.key !== "Tab" || !container) return false;
  const focusables = getFocusableElements(container);
  if (focusables.length === 0) return false;
  const first = focusables[0];
  const last = focusables[focusables.length - 1];
  const active = document.activeElement as HTMLElement | null;
  if (e.shiftKey) {
    if (!active || active === first || !container.contains(active)) {
      e.preventDefault();
      last.focus();
      return true;
    }
  } else if (!active || active === last || !container.contains(active)) {
    e.preventDefault();
    first.focus();
    return true;
  }
  return false;
}
