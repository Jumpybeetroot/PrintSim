import React, { useEffect, useId, useRef } from "react";
import { restoreFocusSafely, trapDialogTabKey } from "../utils/a11y";

interface Props {
  title: string;
  onClose: () => void;
  children: React.ReactNode;
}

export function UpgradeDialog({ title, onClose, children }: Props) {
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
  return (
    <dialog ref={ref} className="gw-options-dialog" aria-labelledby={titleId}
      onCancel={(event) => { event.preventDefault(); onClose(); }}
      onKeyDown={(event) => {
        trapDialogTabKey(event.nativeEvent, ref.current);
        event.stopPropagation();
      }}>
      <header className="gw-options-header">
        <h2 id={titleId}>{title}</h2>
        <button type="button" className="btn" onClick={onClose}>Close</button>
      </header>
      {children}
    </dialog>
  );
}
