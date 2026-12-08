
import { useEffect, useMemo, useState } from 'react'
import {
  Camera,
  Plus,
  Search,
  Video,
  Radio,
  MapPin,
  MoreVertical,
  Pencil,
  Trash2,
  Play,
  X,
  FileVideo,
} from 'lucide-react'

import {
  fetchCameras,
  createCamera,
  updateCamera,
  deleteCamera as deleteCameraApi,
} from '../../../services/cameraService'

const emptyForm = {
  name: '',
  location: '',
  sourceType: 'rtsp',
  source: '',
}

const inputClass =
  'w-full rounded-lg border border-gray-200 bg-white px-3 py-2.5 text-sm text-gray-900 outline-none transition focus:border-[#0077b6] focus:ring-2 focus:ring-[#0077b6]/10 dark:border-white/10 dark:bg-[#101827] dark:text-white'

const cardClass =
  'rounded-xl border border-gray-200 bg-white dark:border-white/10 dark:bg-[#172235]'

export default function CameraManagement({ onSelectCamera }) {
  const [cameras, setCameras] = useState([])
  const [search, setSearch] = useState('')
  const [filter, setFilter] = useState('all')

  const [showForm, setShowForm] = useState(false)
  const [editingCamera, setEditingCamera] = useState(null)
  const [form, setForm] = useState(emptyForm)

  const [error, setError] = useState('')
  const [pageError, setPageError] = useState('')
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)

  // Fetch cameras from backend
  useEffect(() => {
    let cancelled = false

    const loadCameras = async () => {
      try {
        setLoading(true)
        setPageError('')

        const data = await fetchCameras()

        if (!cancelled) {
          setCameras(data)
        }
      } catch (err) {
        if (!cancelled) {
          setPageError(
            err.response?.data?.detail ||
              'Unable to load cameras. Check the backend connection.'
          )
        }
      } finally {
        if (!cancelled) {
          setLoading(false)
        }
      }
    }

    loadCameras()

    return () => {
      cancelled = true
    }
  }, [])

  // Search and filter cameras
  const filteredCameras = useMemo(() => {
    const searchText = search.toLowerCase()

    return cameras.filter(camera => {
      const matchesSearch =
        camera.name.toLowerCase().includes(searchText) ||
        (camera.location || '').toLowerCase().includes(searchText)

      const matchesFilter =
        filter === 'all' || camera.sourceType === filter

      return matchesSearch && matchesFilter
    })
  }, [cameras, search, filter])

  // Open add camera form
  const openAddForm = () => {
    setEditingCamera(null)
    setForm(emptyForm)
    setError('')
    setShowForm(true)
  }

  // Open edit camera form
  const openEditForm = camera => {
    setEditingCamera(camera)

    setForm({
      name: camera.name,
      location: camera.location || '',
      sourceType: camera.sourceType,
      source: camera.source,
    })

    setError('')
    setShowForm(true)
  }

  // Close form
  const closeForm = () => {
    if (saving) return

    setShowForm(false)
    setEditingCamera(null)
    setForm(emptyForm)
    setError('')
  }

  // Add or update camera
  const handleSubmit = async event => {
    event.preventDefault()

    const payload = {
      name: form.name.trim(),
      location: form.location.trim(),
      sourceType: form.sourceType,
      source: form.source.trim(),
    }

    if (!payload.name || !payload.source) {
      setError('Please enter the camera name and video source.')
      return
    }

    if (
      payload.sourceType === 'rtsp' &&
      !/^rtsps?:\/\//i.test(payload.source)
    ) {
      setError('Please enter a valid RTSP URL.')
      return
    }

    try {
      setSaving(true)
      setError('')

      if (editingCamera) {
        const updatedCamera = await updateCamera(
          editingCamera.id,
          payload
        )

        setCameras(previous =>
          previous.map(camera =>
            camera.id === editingCamera.id
              ? updatedCamera
              : camera
          )
        )
      } else {
        const newCamera = await createCamera(payload)

        setCameras(previous => [...previous, newCamera])
      }

      setShowForm(false)
      setEditingCamera(null)
      setForm(emptyForm)
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          'Unable to save camera. Please try again.'
      )
    } finally {
      setSaving(false)
    }
  }

  // Delete camera
  const deleteCamera = async camera => {
    const confirmed = window.confirm(
      `Delete "${camera.name}" from your camera list?`
    )

    if (!confirmed) return

    try {
      setPageError('')

      await deleteCameraApi(camera.id)

      setCameras(previous =>
        previous.filter(item => item.id !== camera.id)
      )
    } catch (err) {
      setPageError(
        err.response?.data?.detail ||
          'Unable to delete camera. Please try again.'
      )
    }
  }

  return (
    <div className="space-y-6 p-6 md:p-8">
      {/* Page heading */}
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">
            Camera Management
          </h1>

          <p className="mt-1 text-sm text-gray-500 dark:text-gray-400">
            Register and manage your surveillance cameras.
          </p>
        </div>

        <button
          type="button"
          onClick={openAddForm}
          className="flex items-center justify-center gap-2 rounded-lg bg-[#0077b6] px-4 py-2.5 text-sm font-medium text-white transition hover:bg-[#03045e]"
        >
          <Plus size={18} />
          Add Camera
        </button>
      </div>

      {/* Backend error */}
      {pageError && (
        <div className="flex items-center justify-between gap-3 rounded-lg bg-red-500/10 px-4 py-3 text-sm text-red-500">
          <span>{pageError}</span>

          <button
            type="button"
            onClick={() => setPageError('')}
            className="shrink-0"
            aria-label="Dismiss error"
          >
            <X size={17} />
          </button>
        </div>
      )}

      {/* Summary cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <SummaryCard
          label="Total Cameras"
          value={cameras.length}
          icon={Camera}
        />

        <SummaryCard
          label="RTSP Sources"
          value={
            cameras.filter(camera => camera.sourceType === 'rtsp').length
          }
          icon={Radio}
        />

        <SummaryCard
          label="Video Files"
          value={
            cameras.filter(camera => camera.sourceType === 'file').length
          }
          icon={FileVideo}
        />
      </div>

      {/* Search and filters */}
      <div
        className={`${cardClass} flex flex-col gap-4 p-4 sm:flex-row sm:items-center sm:justify-between`}
      >
        <div className="relative w-full sm:max-w-sm">
          <Search
            size={17}
            className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"
          />

          <input
            value={search}
            onChange={event => setSearch(event.target.value)}
            placeholder="Search camera or location..."
            className={`${inputClass} pl-10`}
          />
        </div>

        <div className="flex flex-wrap gap-2">
          {[
            { label: 'All Sources', value: 'all' },
            { label: 'RTSP', value: 'rtsp' },
            { label: 'Video Files', value: 'file' },
          ].map(option => (
            <button
              key={option.value}
              type="button"
              onClick={() => setFilter(option.value)}
              className={`rounded-lg px-3.5 py-2 text-sm font-medium transition ${
                filter === option.value
                  ? 'bg-[#0077b6] text-white'
                  : 'border border-gray-200 text-gray-600 hover:bg-gray-50 dark:border-white/10 dark:text-gray-300 dark:hover:bg-white/5'
              }`}
            >
              {option.label}
            </button>
          ))}
        </div>
      </div>

      {/* Camera list heading */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="font-semibold">Registered Cameras</h2>

          <p className="mt-1 text-xs text-gray-500 dark:text-gray-400">
            {filteredCameras.length} camera
            {filteredCameras.length !== 1 ? 's' : ''} displayed
          </p>
        </div>
      </div>

      {/* Camera cards */}
      {loading ? (
        <div
          className={`${cardClass} flex min-h-72 items-center justify-center`}
        >
          <p className="text-sm text-gray-500 dark:text-gray-400">
            Loading cameras...
          </p>
        </div>
      ) : filteredCameras.length > 0 ? (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2 xl:grid-cols-3">
          {filteredCameras.map(camera => (
            <CameraCard
              key={camera.id}
              camera={camera}
              onEdit={() => openEditForm(camera)}
              onDelete={() => deleteCamera(camera)}
              onSelect={() => onSelectCamera?.(camera)}
            />
          ))}
        </div>
      ) : (
        <div
          className={`${cardClass} flex min-h-72 flex-col items-center justify-center px-6 py-12 text-center`}
        >
          <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-[#caf0f8] text-[#0077b6] dark:bg-[#0077b6]/15 dark:text-[#48cae4]">
            <Camera size={30} />
          </div>

          <h3 className="mt-5 font-semibold">
            {cameras.length === 0
              ? 'No cameras registered'
              : 'No matching cameras'}
          </h3>

          <p className="mt-2 max-w-sm text-sm text-gray-500 dark:text-gray-400">
            {cameras.length === 0
              ? 'Add your first camera to start building your surveillance system.'
              : 'Try changing your search or source filter.'}
          </p>

          {cameras.length === 0 && (
            <button
              type="button"
              onClick={openAddForm}
              className="mt-5 flex items-center gap-2 rounded-lg bg-[#0077b6] px-4 py-2.5 text-sm font-medium text-white hover:bg-[#03045e]"
            >
              <Plus size={17} />
              Add Your First Camera
            </button>
          )}
        </div>
      )}

      {/* Add / Edit modal */}
      {showForm && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4">
          <div className="w-full max-w-lg rounded-2xl border border-gray-200 bg-white p-6 shadow-2xl dark:border-white/10 dark:bg-[#172235]">
            <div className="flex items-start justify-between">
              <div>
                <h2 className="text-lg font-semibold">
                  {editingCamera ? 'Edit Camera' : 'Add New Camera'}
                </h2>

                <p className="mt-1 text-sm text-gray-500 dark:text-gray-400">
                  Enter the camera details and video source.
                </p>
              </div>

              <button
                type="button"
                onClick={closeForm}
                disabled={saving}
                className="rounded-lg p-2 text-gray-500 hover:bg-gray-100 disabled:opacity-50 dark:hover:bg-white/10"
                aria-label="Close form"
              >
                <X size={19} />
              </button>
            </div>

            <form onSubmit={handleSubmit} className="mt-6 space-y-5">
              {/* Camera name */}
              <div>
                <label className="mb-2 block text-sm font-medium">
                  Camera Name *
                </label>

                <input
                  value={form.name}
                  onChange={event =>
                    setForm(previous => ({
                      ...previous,
                      name: event.target.value,
                    }))
                  }
                  placeholder="e.g. Main Entrance"
                  className={inputClass}
                  autoFocus
                  required
                />
              </div>

              {/* Camera location */}
              <div>
                <label className="mb-2 block text-sm font-medium">
                  Location
                </label>

                <input
                  value={form.location}
                  onChange={event =>
                    setForm(previous => ({
                      ...previous,
                      location: event.target.value,
                    }))
                  }
                  placeholder="e.g. Building A, Ground Floor"
                  className={inputClass}
                />
              </div>

              {/* Video source type */}
              <div>
                <label className="mb-2 block text-sm font-medium">
                  Video Source *
                </label>

                <div className="grid grid-cols-2 gap-3">
                  <SourceOption
                    selected={form.sourceType === 'rtsp'}
                    icon={Radio}
                    label="RTSP Stream"
                    onClick={() =>
                      setForm(previous => ({
                        ...previous,
                        sourceType: 'rtsp',
                        source: '',
                      }))
                    }
                  />

                  <SourceOption
                    selected={form.sourceType === 'file'}
                    icon={FileVideo}
                    label="Video File"
                    onClick={() =>
                      setForm(previous => ({
                        ...previous,
                        sourceType: 'file',
                        source: '',
                      }))
                    }
                  />
                </div>
              </div>

              {/* Video source */}
              <div>
                <label className="mb-2 block text-sm font-medium">
                  {form.sourceType === 'rtsp'
                    ? 'RTSP URL *'
                    : 'Video File Path *'}
                </label>

                <input
                  value={form.source}
                  onChange={event =>
                    setForm(previous => ({
                      ...previous,
                      source: event.target.value,
                    }))
                  }
                  placeholder={
                    form.sourceType === 'rtsp'
                      ? 'rtsp://username:password@ip:554/stream'
                      : 'D:\\Videos\\camera_test.mp4'
                  }
                  className={inputClass}
                  required
                />

                <p className="mt-2 text-xs text-gray-500 dark:text-gray-400">
                  {form.sourceType === 'rtsp'
                    ? 'Enter the camera stream URL. Keep credentials private.'
                    : 'Enter the video file path accessible from the PC running the Python backend.'}
                </p>
              </div>

              {/* Form error */}
              {error && (
                <p className="rounded-lg bg-red-500/10 px-3 py-2 text-sm text-red-500">
                  {error}
                </p>
              )}

              {/* Form actions */}
              <div className="flex justify-end gap-3 border-t border-gray-200 pt-5 dark:border-white/10">
                <button
                  type="button"
                  onClick={closeForm}
                  disabled={saving}
                  className="rounded-lg border border-gray-200 px-4 py-2.5 text-sm font-medium hover:bg-gray-50 disabled:opacity-50 dark:border-white/10 dark:hover:bg-white/5"
                >
                  Cancel
                </button>

                <button
                  type="submit"
                  disabled={saving}
                  className="rounded-lg bg-[#0077b6] px-5 py-2.5 text-sm font-medium text-white transition hover:bg-[#03045e] disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {saving
                    ? 'Saving...'
                    : editingCamera
                      ? 'Save Changes'
                      : 'Add Camera'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  )
}

function SummaryCard({ label, value, icon: Icon }) {
  return (
    <div className={`${cardClass} p-5`}>
      <div className="flex items-center justify-between">
        <p className="text-sm text-gray-500 dark:text-gray-400">
          {label}
        </p>

        <div className="rounded-lg bg-[#caf0f8] p-2.5 text-[#0077b6] dark:bg-[#0077b6]/15 dark:text-[#48cae4]">
          <Icon size={19} />
        </div>
      </div>

      <p className="mt-3 text-3xl font-bold">{value}</p>
    </div>
  )
}

function SourceOption({ selected, icon: Icon, label, onClick }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`flex items-center gap-3 rounded-lg border p-3 text-left transition ${
        selected
          ? 'border-[#0077b6] bg-[#caf0f8]/40 text-[#0077b6] dark:bg-[#0077b6]/10 dark:text-[#48cae4]'
          : 'border-gray-200 text-gray-600 hover:bg-gray-50 dark:border-white/10 dark:text-gray-300 dark:hover:bg-white/5'
      }`}
    >
      <Icon size={19} />
      <span className="text-sm font-medium">{label}</span>
    </button>
  )
}

function CameraCard({ camera, onEdit, onDelete, onSelect }) {
  const [menuOpen, setMenuOpen] = useState(false)
  const isRTSP = camera.sourceType === 'rtsp'

  return (
    <div
      className={`${cardClass} overflow-hidden transition hover:-translate-y-0.5 hover:shadow-md`}
    >
      {/* Preview placeholder */}
      <div className="relative flex h-40 items-center justify-center bg-gradient-to-br from-[#03045e] to-[#0077b6]">
        <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-white/20 bg-white/10 text-white">
          {isRTSP ? <Radio size={28} /> : <Video size={28} />}
        </div>

        <span className="absolute left-4 top-4 rounded-full border border-white/20 bg-black/20 px-3 py-1 text-xs font-medium text-white">
          {isRTSP ? 'RTSP SOURCE' : 'VIDEO FILE'}
        </span>

        <span className="absolute right-4 top-4 flex items-center gap-1.5 rounded-full bg-white/15 px-2.5 py-1 text-xs text-white">
          <span className="h-1.5 w-1.5 rounded-full bg-amber-300" />
          Not tested
        </span>
      </div>

      <div className="p-5">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <h3 className="truncate font-semibold">{camera.name}</h3>

            <p className="mt-1 flex items-center gap-1.5 text-sm text-gray-500 dark:text-gray-400">
              <MapPin size={14} />
              <span className="truncate">
                {camera.location || 'Location not specified'}
              </span>
            </p>
          </div>

          {/* Camera options */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setMenuOpen(value => !value)}
              className="rounded-lg p-2 text-gray-500 hover:bg-gray-100 dark:hover:bg-white/10"
              aria-label="Camera options"
            >
              <MoreVertical size={18} />
            </button>

            {menuOpen && (
              <div className="absolute right-0 top-10 z-20 w-36 overflow-hidden rounded-lg border border-gray-200 bg-white py-1 shadow-lg dark:border-white/10 dark:bg-[#101827]">
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false)
                    onEdit()
                  }}
                  className="flex w-full items-center gap-2 px-3 py-2 text-sm hover:bg-gray-100 dark:hover:bg-white/10"
                >
                  <Pencil size={14} />
                  Edit
                </button>

                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false)
                    onDelete()
                  }}
                  className="flex w-full items-center gap-2 px-3 py-2 text-sm text-red-500 hover:bg-red-50 dark:hover:bg-red-500/10"
                >
                  <Trash2 size={14} />
                  Delete
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Source details */}
        <div className="mt-4 border-t border-gray-100 pt-4 dark:border-white/10">
          <p className="truncate text-xs text-gray-500 dark:text-gray-400">
            {camera.source}
          </p>

          <button
            type="button"
            onClick={onSelect}
            className="mt-4 flex w-full items-center justify-center gap-2 rounded-lg bg-[#0077b6] px-4 py-2.5 text-sm font-medium text-white transition hover:bg-[#03045e]"
          >
            <Play size={15} />
            Open Monitoring
          </button>
        </div>
      </div>
    </div>
  )
}
