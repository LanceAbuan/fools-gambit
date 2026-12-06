import { Component, type ErrorInfo, type ReactNode } from 'react';
import { Button } from '../components/ui';

interface ErrorBoundaryState {
  error: Error | null;
}

export class AppErrorBoundary extends Component<
  { children: ReactNode },
  ErrorBoundaryState
> {
  override state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  override componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Unhandled UI error', error, info.componentStack);
  }

  private reset = () => this.setState({ error: null });

  override render() {
    if (this.state.error) {
      return (
        <main className="error-fallback">
          <p className="label">System fault</p>
          <h1>Something broke.</h1>
          <p className="muted">
            The interface hit an unexpected error. Your game state is safe on the server.
          </p>
          <div className="cluster">
            <Button variant="primary" onClick={this.reset}>
              Try again
            </Button>
            <Button variant="secondary" onClick={() => window.location.reload()}>
              Reload
            </Button>
          </div>
        </main>
      );
    }
    return this.props.children;
  }
}