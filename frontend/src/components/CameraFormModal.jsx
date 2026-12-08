
import { useState } from 'react'
import { X, Video, FileVideo, Upload } from 'lucide-react'

const initialForm = {
  name: '',
  location: '',
  sourceType: 'rtsp',
  rtspUrl: '',
  videoFile: null,
}

export default function CameraFormModal({ onClose, onSave }) {
  const [form, setForm] = useState(initialForm)
  const [error, setError] = useState('')

  const updateField = (field, value) => {
    setForm(current => ({ ...current, [field]: value }))
    setError('')
  }

  const handleSubmit = (event) => {
    event.preventDefault()

    if (!form.name.trim() || !form.location.trim()) {
      setError('Camera name and location are required.')
      return
    }

    if (form.sourceType === 'rtsp') {
      const url = form.rtspUrl.trim()

      if (!/^rtsps?:\/\//i.test(url)) {
        setError('Enter a valid RTSP or RTSPS stream URL.')
        return
      }
    }

    if (form.sourceType === 'file' && !form.videoFile) {
      setError('Please select a video file.')
      return
    }

    onSave({
      name: form.name.trim(),
      location: form.location.trim(),
      sourceType: form.sourceType,
      source: form.sourceType === 'rtsp'
        ? 'RTSP Camera'
        : 'Video File',
      sourceValue: form.sourceType === 'rtsp'
        ? form.rtspUrl.trim()
        : form.videoFile.name,
      status: 'Not Tested',
    })
  }

  const inputClass =
    'w-full px-3 py-2.5 rounded-lg border border-gray-300 dark:border-white/10 bg-white dark:bg-[#101827] outline-none focus:ring-2 focus:ring-blue-500 text-sm'

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4">
      <div className="w-full max-w-lg rounded-xl bg-white dark:bg-[#172235] text-gray-900 dark:text-white shadow-2xl">

        <div className="flex items-center justify-between p-6 border-b border-gray-200 dark:border-white/10">
          <div>
            <h2 className="text-xl font-semibold">Add New Camera</h2>
            <p className="text-sm text-gray-500 mt-1">
              Register a surveillance source.
            </p>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="p-2 rounded-lg hover:bg-gray-100 dark:hover:bg-white/10"
            aria-label="Close"
          >
            <X size={20} />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-6 space-y-5">

          <div>
            <label className="block text-sm font-medium mb-2">
              Camera Name
            </label>
            <input
              className={inputClass}
              placeholder="e.g. Main Entrance"
              value={form.name}
              onChange={e => updateField('name', e.target.value)}
            />
          </div>

          <div>
            <label className="block text-sm font-medium mb-2">
              Location
            </label>
            <input
              className={inputClass}
              placeholder="e.g. Building A, Ground Floor"
              value={form.location}
              onChange={e => updateField('location', e.target.value)}
            />
          </div>

          <div>
            <label className="block text-sm font-medium mb-2">
              Video Source
            </label>

            <div className="grid grid-cols-2 gap-3">
              <button
                type="button"
                onClick={() => updateField('sourceType', 'rtsp')}
                className={`flex items-center justify-center gap-2 p-3 rounded-lg border text-sm ${
                  form.sourceType === 'rtsp'
                    ? 'border-blue-500 bg-blue-500/10 text-blue-500'
                    : 'border-gray-300 dark:border-white/10'
                }`}
              >
                <Video size={18} />
                RTSP Camera
              </button>

              <button
                type="button"
                onClick={() => updateField('sourceType', 'file')}
                className={`flex items-center justify-center gap-2 p-3 rounded-lg border text-sm ${
                  form.sourceType === 'file'
                    ? 'border-blue-500 bg-blue-500/10 text-blue-500'
                    : 'border-gray-300 dark:border-white/10'
                }`}
              >
                <FileVideo size={18} />
                Video File
              </button>
            </div>
          </div>

          {form.sourceType === 'rtsp' ? (
            <div>
              <label className="block text-sm font-medium mb-2">
                RTSP Stream URL
              </label>
              <input
                className={inputClass}
                placeholder="rtsp://camera-ip:554/stream"
                value={form.rtspUrl}
                onChange={e => updateField('rtspUrl', e.target.value)}
              />
              <p className="text-xs text-gray-500 mt-2">
                Camera credentials should be handled securely when backend
                integration is implemented.
              </p>
            </div>
          ) : (
            <div>
              <label className="block text-sm font-medium mb-2">
                Select Video
              </label>

              <label className="flex flex-col items-center justify-center gap-2 p-6 border-2 border-dashed border-gray-300 dark:border-white/20 rounded-lg cursor-pointer hover:border-blue-500">
                <Upload size={25} className="text-blue-500" />

                <span className="text-sm">
                  {form.videoFile
                    ? form.videoFile.name
                    : 'Choose a video file'}
                </span>

                <span className="text-xs text-gray-500">
                  Supported by browser video file selection
                </span>

                <input
                  type="file"
                  accept="video/*"
                  className="hidden"
                  onChange={e =>
                    updateField('videoFile', e.target.files?.[0] || null)
                  }
                />
              </label>
            </div>
          )}

          {error && (
            <p className="text-sm text-red-500">{error}</p>
          )}

          <div className="flex justify-end gap-3 pt-3 border-t border-gray-200 dark:border-white/10">
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2 rounded-lg border border-gray-300 dark:border-white/10 text-sm"
            >
              Cancel
            </button>

            <button
              type="submit"
              className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-sm"
            >
              Register Camera
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
