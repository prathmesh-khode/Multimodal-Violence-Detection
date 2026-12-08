
import { X, Camera, MapPin, Radio, Video, Activity } from 'lucide-react'

function maskRtspUrl(url = '') {
  try {
    const parsed = new URL(url)
    if (parsed.username || parsed.password) {
      parsed.username = '••••'
      parsed.password = '••••'
    }
    return parsed.toString()
  } catch {
    return url
  }
}

export default function CameraDetailsModal({ camera, onClose }) {
  if (!camera) return null

  const isRtsp = camera.sourceType === 'rtsp'

  const details = [
    {
      label: 'Camera Name',
      value: camera.name,
      icon: Camera,
    },
    {
      label: 'Location',
      value: camera.location,
      icon: MapPin,
    },
    {
      label: 'Source Type',
      value: isRtsp ? 'RTSP Camera' : 'Video File',
      icon: isRtsp ? Radio : Video,
    },
    {
      label: 'Source',
      value: isRtsp
        ? maskRtspUrl(camera.sourceValue)
        : camera.sourceValue,
      icon: Activity,
    },
    {
      label: 'Connection Status',
      value: camera.status || 'Not Tested',
      icon: Activity,
    },
  ]

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4">
      <div className="w-full max-w-lg rounded-2xl border border-gray-200 bg-white p-6 shadow-2xl dark:border-slate-700 dark:bg-slate-900">

        <div className="mb-6 flex items-center justify-between">
          <div>
            <h2 className="text-xl font-semibold text-gray-900 dark:text-white">
              Camera Details
            </h2>
            <p className="mt-1 text-sm text-gray-500 dark:text-slate-400">
              Configuration and registration information
            </p>
          </div>

          <button
            onClick={onClose}
            className="rounded-lg p-2 text-gray-500 hover:bg-gray-100 dark:hover:bg-slate-800"
            aria-label="Close camera details"
          >
            <X size={20} />
          </button>
        </div>

        <div className="space-y-4">
          {details.map(({ label, value, icon: Icon }) => (
            <div
              key={label}
              className="flex items-start gap-3 rounded-xl bg-gray-50 p-4 dark:bg-slate-800/70"
            >
              <Icon
                size={19}
                className="mt-0.5 text-sky-600 dark:text-sky-400"
              />

              <div className="min-w-0">
                <p className="text-xs font-medium uppercase tracking-wide text-gray-500 dark:text-slate-400">
                  {label}
                </p>
                <p className="mt-1 break-all text-sm font-medium text-gray-900 dark:text-white">
                  {value || 'Not available'}
                </p>
              </div>
            </div>
          ))}
        </div>

        <div className="mt-6 flex justify-end">
          <button
            onClick={onClose}
            className="rounded-lg bg-sky-600 px-5 py-2.5 text-sm font-medium text-white transition hover:bg-sky-700"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  )
}
