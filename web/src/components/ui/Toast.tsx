import * as RadixToast from '@radix-ui/react-toast';
import { X } from 'lucide-react';
import { useCallback, useMemo, useState, type ReactNode } from 'react';
import { cx } from './cx';
import {
  ToastContext,
  type ToastContextValue,
  type ToastInput,
  type ToastRecord,
} from './toast-context';

let toastCounter = 0;

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<ToastRecord[]>([]);

  const dismiss = useCallback((id: string) => {
    setToasts((current) => current.filter((toast) => toast.id !== id));
  }, []);

  const toast = useCallback((input: ToastInput) => {
    toastCounter += 1;
    const id = `toast-${toastCounter}`;
    setToasts((current) => [...current.slice(-4), { ...input, id }]);
    return id;
  }, []);

  const value = useMemo<ToastContextValue>(
    () => ({ toasts, toast, dismiss }),
    [toasts, toast, dismiss],
  );

  return (
    <ToastContext.Provider value={value}>
      <RadixToast.Provider swipeDirection="right">
        {children}
        {toasts.map((item) => (
          <RadixToast.Root
            key={item.id}
            className={cx('ui-toast', `ui-toast--${item.tone ?? 'neutral'}`)}
            duration={item.durationMs ?? 5000}
            onOpenChange={(open) => {
              if (!open) dismiss(item.id);
            }}
          >
            <div className="ui-toast__body">
              <RadixToast.Title className="ui-toast__title">{item.title}</RadixToast.Title>
              {item.description ? (
                <RadixToast.Description className="ui-toast__description">
                  {item.description}
                </RadixToast.Description>
              ) : null}
            </div>
            <RadixToast.Close className="ui-toast__close" aria-label="Dismiss notification">
              <X size={16} strokeWidth={1.75} />
            </RadixToast.Close>
          </RadixToast.Root>
        ))}
        <RadixToast.Viewport className="ui-toast__viewport" />
      </RadixToast.Provider>
    </ToastContext.Provider>
  );
}

export { useToast } from './toast-context';