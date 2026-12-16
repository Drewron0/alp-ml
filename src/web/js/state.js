// Lightweight application state preventing stale async race overwrites

export const appState = {
  activeWorkspace: "simulator",
  predictSeq: 0,
  predictAbort: null,
  realCohorts: [],
  realVerified: [],
  realSummary: null,
  mlopsData: null,
};

export function nextPredictionToken() {
  if (appState.predictAbort) {
    appState.predictAbort.abort();
  }
  appState.predictSeq += 1;
  appState.predictAbort = new AbortController();
  return {
    seq: appState.predictSeq,
    signal: appState.predictAbort.signal,
  };
}

export function isLatestPrediction(seq) {
  return seq === appState.predictSeq;
}
