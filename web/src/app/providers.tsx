import { TooltipProvider } from '@radix-ui/react-tooltip';
import { MotionConfig } from 'motion/react';
import { useEffect, type ReactNode } from 'react';
import { ToastProvider } from '../components/ui';
import { bindSocketToStores } from '../lib/stores/bindings';
import { useSettingsStore } from '../lib/stores/settings';
import { applyTheme } from '../lib/theme';
import { socket } from '../lib/ws';

function ThemeSync() {
  const theme = useSettingsStore((state) => state.theme);
  const syncSystemTheme = useSettingsStore((state) => state.syncSystemTheme);

  useEffect(() => {
    applyTheme(theme);
  }, [theme]);

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const query = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = () => syncSystemTheme();
    query.addEventListener('change', onChange);
    return () => query.removeEventListener('change', onChange);
  }, [syncSystemTheme]);

  return null;
}

function SocketBridge() {
  useEffect(() => {
    const unbind = bindSocketToStores();
    socket.start();
    return () => {
      unbind();
      socket.stop();
    };
  }, []);
  return null;
}

export function AppProviders({ children }: { children: ReactNode }) {
  return (
    <MotionConfig reducedMotion="user">
      <TooltipProvider delayDuration={300}>
        <ToastProvider>
          <ThemeSync />
          <SocketBridge />
          {children}
        </ToastProvider>
      </TooltipProvider>
    </MotionConfig>
  );
}