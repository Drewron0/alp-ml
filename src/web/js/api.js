// Fetch client with AbortController cancellation and structured error normalization

export class ApiClientError extends Error {
  constructor(message, status = 0, detail = null) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.detail = detail;
  }
}

export async function apiRequest(url, options = {}, timeoutMs = 10000) {
  const timeoutCtrl = new AbortController();
  const externalSignal = options.signal;
  if (externalSignal && externalSignal.aborted) {
    throw new DOMException("Request aborted", "AbortError");
  }
  const onExternalAbort = () => timeoutCtrl.abort();
  if (externalSignal) {
    externalSignal.addEventListener("abort", onExternalAbort, { once: true });
  }
  const timer = setTimeout(() => timeoutCtrl.abort(), timeoutMs);

  const startedAt = performance.now();
  try {
    const response = await fetch(url, {
      ...options,
      signal: timeoutCtrl.signal,
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
    });
    const elapsedMs = Math.round(performance.now() - startedAt);
    const contentType = response.headers.get("content-type") || "";
    const payload = contentType.includes("application/json")
      ? await response.json()
      : await response.text();

    if (!response.ok) {
      const msg = extractErrorMessage(payload, response.status);
      throw new ApiClientError(msg, response.status, payload);
    }
    return { data: payload, elapsedMs };
  } catch (err) {
    if (err && err.name === "AbortError") {
      throw err;
    }
    if (err instanceof ApiClientError) {
      throw err;
    }
    throw new ApiClientError("Network unreachable or local server offline.", 0, null);
  } finally {
    clearTimeout(timer);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }
}

function extractErrorMessage(payload, status) {
  if (payload && typeof payload === "object") {
    if (typeof payload.detail === "string") {
      return payload.detail;
    }
    if (Array.isArray(payload.detail) && payload.detail.length > 0) {
      const first = payload.detail[0];
      const loc = Array.isArray(first.loc) ? first.loc.join(".") : "input";
      return `${loc}: ${first.msg || "Invalid field value."}`;
    }
    if (payload.detail && typeof payload.detail === "object" && payload.detail.reason) {
      return payload.detail.reason;
    }
  }
  return `Request failed with HTTP ${status}.`;
}
