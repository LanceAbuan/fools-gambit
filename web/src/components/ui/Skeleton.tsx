import type { CSSProperties, HTMLAttributes } from 'react';
import { cx } from './cx';

export interface SkeletonProps extends HTMLAttributes<HTMLDivElement> {
  width?: CSSProperties['width'];
  height?: CSSProperties['height'];
  lines?: number;
}

export function Skeleton({ width, height, lines = 1, className, style, ...rest }: SkeletonProps) {
  if (lines > 1) {
    return (
      <div className={cx('ui-skeleton-group', className)} {...rest}>
        {Array.from({ length: lines }, (_, index) => (
          <div
            key={index}
            className="ui-skeleton"
            style={{ width: index === lines - 1 ? '72%' : width, height }}
          />
        ))}
      </div>
    );
  }
  return (
    <div
      className={cx('ui-skeleton', className)}
      style={{ width, height, ...style }}
      aria-hidden="true"
      {...rest}
    />
  );
}