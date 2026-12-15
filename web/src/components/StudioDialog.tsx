import React, { useEffect, useId, useRef } from "react";
import { createPortal } from "react-dom";
import { restoreFocusSafely, trapDialogTabKey } from "../utils/a11y";

interface Props {
  title: string;
  onClose: () => void;
  children: React.ReactNode;
  className?: string;
  headerLink?: React.ReactNode;
}

export function StudioDialog({ title, onClose, children, className, headerLink }: Props) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    dialog.showModal();
    return () => {
      dialog.close();
      restoreFocusSafely(opener);
    };
  }, []);
  const content = (
    <dialog ref={ref} className={className ? `gw-options-dialog ${className}` : "gw-options-dialog"} aria-labelledby={titleId}
      onCancel={(event) => { event.preventDefault(); onClose(); }}
      onKeyDown={(event) => {
        trapDialogTabKey(event.nativeEvent, ref.current);
        event.stopPropagation();
      }}>
      <header className="gw-options-header">
        <h2 id={titleId}>{title}</h2>
        {headerLink}
        <button type="button" className="btn" onClick={onClose}>Close</button>
      </header>
      {children}
    </dialog>
  );
  // A native modal blocks the document even when its sidebar is hidden at a breakpoint.
  return typeof document === "undefined" ? content : createPortal(content, document.body);
}
