import * as RadixTooltip from '@radix-ui/react-tooltip';
import type { ComponentPropsWithoutRef, ReactNode } from 'react';
import { cx } from './cx';

export const TooltipProvider = RadixTooltip.Provider;

export interface TooltipProps {
  label: ReactNode;
  children: ReactNode;
  side?: ComponentPropsWithoutRef<typeof RadixTooltip.Content>['side'];
  align?: ComponentPropsWithoutRef<typeof RadixTooltip.Content>['align'];
  delayDuration?: number;
}

export function Tooltip({
  label,
  children,
  side = 'top',
  align = 'center',
  delayDuration = 300,
}: TooltipProps) {
  return (
    <RadixTooltip.Root delayDuration={delayDuration}>
      <RadixTooltip.Trigger asChild>{children}</RadixTooltip.Trigger>
      <RadixTooltip.Portal>
        <RadixTooltip.Content
          className="ui-tooltip__content"
          side={side}
          align={align}
          sideOffset={6}
        >
          {label}
          <RadixTooltip.Arrow className="ui-tooltip__arrow" width={10} height={5} />
        </RadixTooltip.Content>
      </RadixTooltip.Portal>
    </RadixTooltip.Root>
  );
}

export function TooltipContent({
  className,
  ...rest
}: ComponentPropsWithoutRef<typeof RadixTooltip.Content>) {
  return <RadixTooltip.Content className={cx('ui-tooltip__content', className)} {...rest} />;
}