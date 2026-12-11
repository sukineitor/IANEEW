import type { BrainCortexState, DialogueTurn } from '../types/brain';

const DB_NAME = 'noema_cortex_db';
const DB_VERSION = 1;
const STORE_NAME = 'cortex_store';

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB unavailable'));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function idbGet<T>(key: string): Promise<T | null> {
  try {
    const db = await openDb();
    return await new Promise<T | null>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const req = store.get(key);
      req.onsuccess = () => resolve((req.result as T) ?? null);
      req.onerror = () => reject(req.error);
    });
  } catch {
    return null;
  }
}

export async function idbSet<T>(key: string, value: T): Promise<void> {
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      const req = store.put(value, key);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
    });
  } catch {
    // Fallback silently to localStorage if IndexedDB fails
  }
}

export async function loadPersistedCortex(
  fallbackKey: string
): Promise<BrainCortexState | null> {
  const fromIdb = await idbGet<BrainCortexState>('brain_state');
  if (fromIdb && fromIdb.neuromodulators && Array.isArray(fromIdb.memories)) {
    return {
      ...fromIdb,
      evolutionCycles: fromIdb.evolutionCycles ?? 0,
      autoLinksDiscovered: fromIdb.autoLinksDiscovered ?? 0,
    };
  }
  try {
    const raw = localStorage.getItem(fallbackKey);
    if (raw) {
      const parsed = JSON.parse(raw) as BrainCortexState;
      if (parsed && parsed.neuromodulators && Array.isArray(parsed.memories)) {
        return {
          ...parsed,
          evolutionCycles: parsed.evolutionCycles ?? 0,
          autoLinksDiscovered: parsed.autoLinksDiscovered ?? 0,
        };
      }
    }
  } catch {
    // Ignore parse error
  }
  return null;
}

export async function loadPersistedDialogue(
  fallbackKey: string
): Promise<DialogueTurn[] | null> {
  const fromIdb = await idbGet<DialogueTurn[]>('dialogue_history');
  if (Array.isArray(fromIdb) && fromIdb.length > 0) {
    return fromIdb;
  }
  try {
    const raw = localStorage.getItem(fallbackKey);
    if (raw) {
      const parsed = JSON.parse(raw) as DialogueTurn[];
      if (Array.isArray(parsed) && parsed.length > 0) {
        return parsed;
      }
    }
  } catch {
    // Ignore parse error
  }
  return null;
}

export async function savePersistedCortex(
  brain: BrainCortexState,
  dialogue: DialogueTurn[],
  fallbackBrainKey: string,
  fallbackDialogueKey: string
): Promise<void> {
  await Promise.all([
    idbSet('brain_state', brain),
    idbSet('dialogue_history', dialogue),
  ]);
  // Lightweight mirror in localStorage without heavy image base64 blobs
  try {
    const compactBrain: BrainCortexState = {
      ...brain,
      visualGallery: brain.visualGallery.slice(0, 4),
    };
    localStorage.setItem(fallbackBrainKey, JSON.stringify(compactBrain));
    localStorage.setItem(fallbackDialogueKey, JSON.stringify(dialogue.slice(-40)));
  } catch {
    // Ignore localStorage 5MB limit since IndexedDB holds full unbounded history
  }
}
