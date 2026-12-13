/** Tie completion to both request identity and inputs, even for A → B → A. */
export class LatestRequest {
  private controller: AbortController | null = null;

  start(): AbortController {
    this.clear();
    this.controller = new AbortController();
    return this.controller;
  }

  current(controller: AbortController): boolean {
    return this.controller === controller && !controller.signal.aborted;
  }

  clear(): void {
    this.controller?.abort();
    this.controller = null;
  }
}

export function matchingResult<T>(
  completed: { key: string; data: T } | null, key: string
): T | null {
  return completed?.key === key ? completed.data : null;
}
