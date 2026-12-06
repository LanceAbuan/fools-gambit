import { useStore } from 'zustand';
import { createStore, type StateCreator, type StoreApi } from 'zustand/vanilla';

/**
 * Bind a vanilla Zustand store to a React hook. The vanilla store is exported
 * alongside the hook so feature code and tests can use the same API without a
 * React renderer.
 */
export function createBoundStore<T>(
  initializer: StateCreator<T, [], []>,
): {
  store: StoreApi<T>;
  useStore: <U>(selector: (state: T) => U) => U;
} {
  const store = createStore<T>()(initializer);
  return {
    store,
    useStore: <U,>(selector: (state: T) => U) => useStore(store, selector),
  };
}