/**
 * REST API Client connecting React (Vite) Frontend to FastAPI Backend.
 * - Local dev (npm run dev): defaults to http://127.0.0.1:8000
 * - Vercel All-in-One production: uses same-origin relative /api/* paths
 * - Custom backend host: override with VITE_API_URL
 */

const DEFAULT_API_BASE = import.meta.env.DEV ? "http://127.0.0.1:8000" : "";

export const API_BASE_URL = (
  import.meta.env.VITE_API_URL ?? DEFAULT_API_BASE
).replace(/\/+$/, "");

async function apiRequest(path, { method = "GET", token = null, body = null } = {}) {
  const headers = { "Content-Type": "application/json" };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method,
      headers,
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new Error(
      `Cannot connect to FastAPI backend at ${API_BASE_URL}. Make sure uvicorn is running.`
    );
  }

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(data.detail || `Request failed (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return data;
}

export function loginUser(username, password) {
  return apiRequest("/api/login", {
    method: "POST",
    body: { username, password },
  });
}

export function fetchDashboardOverview(token) {
  return apiRequest("/api/dashboard/overview", { token });
}

export function predictCustomer(token, customerPayload) {
  return apiRequest("/api/predict", {
    method: "POST",
    token,
    body: customerPayload,
  });
}

export function fetchRecentPredictions(token, limit = 8) {
  return apiRequest(`/api/predictions/recent?limit=${limit}`, { token });
}

export function fetchFairnessAudit(token) {
  return apiRequest("/api/fairness/audit", { token });
}
