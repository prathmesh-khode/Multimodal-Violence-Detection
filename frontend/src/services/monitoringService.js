// services/monitoringService.js
// Same base-URL convention as alertService.js: host from VITE_API_BASE_URL,
// every path starts with /api.

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/$/, '')

async function request(method, path) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    method,
    headers: { Accept: 'application/json' },
  })

  let body = null
  try {
    body = await response.json()
  } catch {
    // empty or non-JSON body
  }

  if (!response.ok) {
    const detail = body?.detail
    const err = new Error(
      typeof detail === 'string' ? detail : `Request failed (${response.status})`
    )
    err.status = response.status
    throw err
  }

  return body
}

const base = id => `/api/cameras/${encodeURIComponent(id)}/monitoring`

export const startMonitoring = id => request('POST', `${base(id)}/start`)
export const stopMonitoring = id => request('POST', `${base(id)}/stop`)
export const fetchMonitoringStatus = id => request('GET', `${base(id)}/status`)

export const streamUrl = (id, key = 0) =>
  `${API_BASE_URL}${base(id)}/stream?k=${key}`

export const eventsUrl = id => `${API_BASE_URL}${base(id)}/events`