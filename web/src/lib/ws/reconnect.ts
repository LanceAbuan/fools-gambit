export interface ReconnectOptions {
  baseMs: number;
  maxMs: number;
  isAllowed: () => boolean;
  onRetry: () => void;
}

/** Owns the exponential backoff timer. One pending retry at a time. */
export class ReconnectController {
  private attempt = 0;
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(private readonly options: ReconnectOptions) {}

  get pending(): boolean {
    return this.timer !== null;
  }

  get attemptCount(): number {
    return this.attempt;
  }

  reset(): void {
    this.attempt = 0;
  }

  schedule(): void {
    if (this.timer !== null || !this.options.isAllowed()) return;
    const delay = Math.min(
      this.options.maxMs,
      this.options.baseMs * 2 ** this.attempt,
    );
    this.attempt += 1;
    this.timer = setTimeout(() => {
      this.timer = null;
      if (this.options.isAllowed()) this.options.onRetry();
    }, delay);
  }

  cancel(): void {
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
  }
}