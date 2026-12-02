import React, { useCallback, useEffect, useRef, useState } from "react";

interface DebouncedNumberInputProps {
  id: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  title?: string;
  className?: string;
  disabled?: boolean;
  debounceMs?: number;
  onCommit: (nextValue: number) => void;
}

/**
 * Controlled numeric input with local draft state and debounced commit.
 * Typing or repeatedly clicking browser spinner arrows updates the displayed value
 * immediately at 60 FPS and coalesces backend updates into a single request,
 * while blurring or pressing Enter flushes immediately.
 */
export const DebouncedNumberInput: React.FC<DebouncedNumberInputProps> = ({
  id,
  value,
  min,
  max,
  step,
  title,
  className,
  disabled,
  debounceMs = 160,
  onCommit,
}) => {
  const [draft, setDraft] = useState<string>(String(value));
  const timerRef = useRef<number | null>(null);
  const lastCommittedRef = useRef<number>(value);
  const onCommitRef = useRef(onCommit);
  onCommitRef.current = onCommit;

  useEffect(() => {
    lastCommittedRef.current = value;
    setDraft(String(value));
  }, [value]);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
    };
  }, []);

  const clampValue = useCallback(
    (v: number): number => {
      let out = v;
      if (min !== undefined && out < min) out = min;
      if (max !== undefined && out > max) out = max;
      return out;
    },
    [min, max]
  );

  const flushCommit = useCallback(
    (raw: string) => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
      const trimmed = raw.trim();
      if (trimmed === "" || trimmed === "-" || trimmed === "+") {
        setDraft(String(lastCommittedRef.current));
        return;
      }
      const parsed = Number(trimmed);
      if (!Number.isFinite(parsed)) {
        setDraft(String(lastCommittedRef.current));
        return;
      }
      const clamped = clampValue(parsed);
      setDraft(String(clamped));
      if (clamped !== lastCommittedRef.current) {
        lastCommittedRef.current = clamped;
        onCommitRef.current(clamped);
      }
    },
    [clampValue]
  );

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const raw = e.target.value;
    setDraft(raw);
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    const trimmed = raw.trim();
    if (trimmed === "" || trimmed === "-" || trimmed === "+") return;
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) return;
    const clamped = clampValue(parsed);
    timerRef.current = window.setTimeout(() => {
      timerRef.current = null;
      if (clamped !== lastCommittedRef.current) {
        lastCommittedRef.current = clamped;
        onCommitRef.current(clamped);
      }
    }, debounceMs);
  };

  return (
    <input
      id={id}
      type="number"
      min={min}
      max={max}
      step={step}
      value={draft}
      title={title}
      className={className}
      disabled={disabled}
      onChange={handleChange}
      onBlur={() => flushCommit(draft)}
      onKeyDown={(e) => {
        if (e.key === "Enter") {
          flushCommit(draft);
        }
      }}
    />
  );
};
