export interface ValidationIssue {
  path: string;
  code: string;
  message: string;
}

/** The server answered with a non-2xx status. Never includes request headers. */
export class ApiError extends Error {
  readonly status: number;
  readonly detail: unknown;

  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

/** The backend could not be reached. */
export class NetworkError extends Error {
  constructor(message = 'backend unreachable') {
    super(message);
    this.name = 'NetworkError';
  }
}

/** The request exceeded its configured timeout. */
export class TimeoutError extends NetworkError {
  constructor(message = 'request timed out') {
    super(message);
    this.name = 'TimeoutError';
  }
}

/** A 2xx response did not match the pinned schema. Body is never attached. */
export class ResponseValidationError extends Error {
  readonly path: string;
  readonly issues: ValidationIssue[];

  constructor(path: string, issues: ValidationIssue[]) {
    super(`Response validation failed for ${path}`);
    this.name = 'ResponseValidationError';
    this.path = path;
    this.issues = issues;
  }
}