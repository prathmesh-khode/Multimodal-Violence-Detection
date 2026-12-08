
import axios from 'axios'

const api = axios.create({
  baseURL: `${import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'}/api`,
})

const normalizeCamera = camera => ({
  ...camera,
  sourceType: camera.source_type,
})

export async function fetchCameras() {
  const response = await api.get('/cameras')
  return response.data.items.map(normalizeCamera)
}

export async function createCamera(camera) {
  const response = await api.post('/cameras', {
    name: camera.name,
    location: camera.location,
    source_type: camera.sourceType,
    source: camera.source,
    enabled: true,
  })

  return normalizeCamera(response.data)
}

export async function updateCamera(cameraId, camera) {
  const response = await api.put(`/cameras/${cameraId}`, {
    name: camera.name,
    location: camera.location,
    source_type: camera.sourceType,
    source: camera.source,
    enabled: true,
  })

  return normalizeCamera(response.data)
}

export async function deleteCamera(cameraId) {
  const response = await api.delete(`/cameras/${cameraId}`)
  return response.data
}
