// The backend has no "list my running jobs" endpoint for analysis jobs and
// question sets, so the id returned when one is started is remembered for
// this browser tab (sessionStorage: ids only, never content) to keep showing
// its progress after navigation or a reload.

type Kind = "analysisJob" | "questionSet";

const key = (kind: Kind, documentId: number) => `thesisguard.${kind}.${documentId}`;

export const jobMemory = {
  get(kind: Kind, documentId: number): number | null {
    try {
      const value = Number(sessionStorage.getItem(key(kind, documentId)));
      return Number.isInteger(value) && value > 0 ? value : null;
    } catch {
      return null;
    }
  },
  set(kind: Kind, documentId: number, id: number): void {
    try {
      sessionStorage.setItem(key(kind, documentId), String(id));
    } catch {
      /* ignore */
    }
  },
  clear(kind: Kind, documentId: number): void {
    try {
      sessionStorage.removeItem(key(kind, documentId));
    } catch {
      /* ignore */
    }
  },
};
