import { Monitor, Moon, Sun } from 'lucide-react';
import { useSettingsStore } from '../../lib/stores/settings';
import type { ThemePreference } from '../../lib/theme';
import { IconButton } from './IconButton';

const ICONS: Record<ThemePreference, typeof Sun> = {
  light: Sun,
  dark: Moon,
  system: Monitor,
};

const LABELS: Record<ThemePreference, string> = {
  light: 'Theme: light. Switch to dark.',
  dark: 'Theme: dark. Switch to system.',
  system: 'Theme: system. Switch to light.',
};

export function ThemeToggle() {
  const theme = useSettingsStore((state) => state.theme);
  const cycleTheme = useSettingsStore((state) => state.cycleTheme);
  const Icon = ICONS[theme];
  return (
    <IconButton
      label={LABELS[theme]}
      icon={<Icon size={18} strokeWidth={1.75} />}
      onClick={cycleTheme}
      data-theme-preference={theme}
    />
  );
}