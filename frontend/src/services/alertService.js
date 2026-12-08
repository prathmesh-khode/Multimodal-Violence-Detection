const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/$/, '')

async function requestJson(path, signal) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })

  if (!response.ok) {
    let message = `Request failed (${response.status})`

    try {
      const body = await response.json()
      if (body.detail) message = body.detail
    } catch {
      // Retain the HTTP status message for non-JSON responses.
    }

    throw new Error(message)
  }

  return response.json()
}

export async function fetchAlerts({ signal } = {}) {
  const data = await requestJson('/api/alerts', signal)

  if (!Array.isArray(data.items)) {
    throw new Error('The alerts API returned an unexpected response.')
  }

  return data.items
}

export function fetchAlertById(eventId, { signal } = {}) {
  return requestJson(`/api/alerts/${encodeURIComponent(eventId)}`, signal)
}

export function getAlertClipUrl(alert) {
  if (!alert?.clip_url) return null

  return new URL(alert.clip_url, `${API_BASE_URL}/`).toString()
}
