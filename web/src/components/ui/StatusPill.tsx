import type { HTMLAttributes, ReactNode } from 'react';
import { cx } from './cx';

export type StatusTone = 'neutral' | 'live' | 'positive' | 'warning' | 'danger' | 'info';

export interface StatusPillProps extends HTMLAttributes<HTMLSpanElement> {
  tone?: StatusTone;
  icon?: ReactNode;
  /** Animate the leading dot for live states. */
  pulse?: boolean;
}

export function StatusPill({
  tone = 'neutral',
  icon,
  pulse = false,
  className,
  children,
  ...rest
}: StatusPillProps) {
  return (
    <span className={cx('ui-status-pill', `ui-status-pill--${tone}`, className)} {...rest}>
      {icon ?? (
        <span
          className={cx('ui-status-pill__dot', pulse && 'animate-pulse')}
          aria-hidden="true"
        />
      )}
      <span className="ui-status-pill__label">{children}</span>
    </span>
  );
}