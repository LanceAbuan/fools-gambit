import {
  applyTheme,
  persistTheme,
  readStoredTheme,
  resolveTheme,
  type ResolvedTheme,
  type ThemePreference,
} from '../theme';
import { createBoundStore } from './createBoundStore';

export interface SettingsState {
  /** User preference. `system` follows the OS color scheme. */
  theme: ThemePreference;
  /** Effective theme currently applied to <html>. */
  resolvedTheme: ResolvedTheme;
  setTheme: (theme: ThemePreference) => void;
  cycleTheme: () => void;
  /** Re-resolve when the OS theme changes; no-op unless preference is `system`. */
  syncSystemTheme: () => void;
}

const initialTheme = readStoredTheme();

const { store, useStore } = createBoundStore<SettingsState>((set, get) => ({
  theme: initialTheme,
  resolvedTheme: resolveTheme(initialTheme),
  setTheme: (theme) => {
    persistTheme(theme);
    set({ theme, resolvedTheme: applyTheme(theme) });
  },
  cycleTheme: () => {
    const order: ThemePreference[] = ['system', 'light', 'dark'];
    const current = get().theme;
    const next = order[(order.indexOf(current) + 1) % order.length] ?? 'system';
    get().setTheme(next);
  },
  syncSystemTheme: () => {
    if (get().theme !== 'system') return;
    set({ resolvedTheme: applyTheme('system') });
  },
}));

export const settingsStore = store;
export const useSettingsStore = useStore;