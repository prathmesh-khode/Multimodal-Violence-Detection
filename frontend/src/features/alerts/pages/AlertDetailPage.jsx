import { useEffect, useState } from 'react'
import {
  ArrowLeft,
  AlertTriangle,
  CalendarClock,
  CircleAlert,
  Film,
  LoaderCircle,
  Video,
} from 'lucide-react'
import {
  fetchAlertById,
  getAlertClipUrl,
} from '../../../services/alertService'

const modelLabels = {
  dl: 'Deep Learning (DL)',
  ast: 'Audio Spectrogram Transformer (AST)',
  ml: 'Machine Learning (ML)',
}

const clipStatusText = {
  pending: 'Waiting for post-event footage',
  recording: 'Recording post-event footage',
  queued: 'Clip queued for processing',
  saved: 'Clip saved and ready',
  failed: 'Clip generation failed',
}

function formatTimestamp(value) {
  if (!value) return 'Unavailable'

  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString()
}

function formatScore(value) {
  return typeof value === 'number' && Number.isFinite(value)
    ? value.toFixed(3)
    : 'Unavailable'
}

function formatSourceTime(value) {
  return typeof value === 'number' && Number.isFinite(value)
    ? `${value.toFixed(2)} s`
    : 'Unavailable'
}

export default function AlertDetailPage({ eventId, onBack }) {
  const [alert, setAlert] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!eventId) {
      setError('No alert event was selected.')
      setLoading(false)
      return undefined
    }

    const controller = new AbortController()

    async function loadAlert() {
      setLoading(true)
      setError('')

      try {
        const data = await fetchAlertById(eventId, {
          signal: controller.signal,
        })
        setAlert(data)
      } catch (err) {
        if (err.name !== 'AbortError') {
          setError(err.message || 'Unable to load alert details.')
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      }
    }

    loadAlert()
    return () => controller.abort()
  }, [eventId])

  if (loading) {
    return (
      <div className="flex min-h-[50vh] items-center justify-center gap-3 text-sm text-gray-500">
        <LoaderCircle size={20} className="animate-spin" />
        Loading alert details...
      </div>
    )
  }

  if (error || !alert) {
    return (
      <div className="space-y-4 p-6 md:p-8">
        <button
          type="button"
          onClick={onBack}
          className="inline-flex items-center gap-2 text-sm font-medium text-blue-500 hover:underline"
        >
          <ArrowLeft size={16} />
          Back to Alerts
        </button>

        <div className="rounded-xl border border-red-200 bg-red-50 p-5 text-sm text-red-600 dark:border-red-500/20 dark:bg-red-500/10 dark:text-red-300">
          <p className="font-semibold">Unable to load alert</p>
          <p className="mt-1">{error || 'Alert not found.'}</p>
        </div>
      </div>
    )
  }

  const clipStatus = alert.clip?.status || 'pending'
  const clipUrl = getAlertClipUrl(alert)
  const modelScores = alert.model_scores || {}

  return (
    <div className="space-y-6 p-6 md:p-8">
      <button
        type="button"
        onClick={onBack}
        className="inline-flex items-center gap-2 text-sm font-medium text-blue-500 hover:underline"
      >
        <ArrowLeft size={16} />
        Back to Alerts
      </button>

      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-start">
        <div>
          <p className="text-sm text-gray-500">Confirmed detection event</p>
          <h1 className="mt-1 text-2xl font-bold">Alert Details</h1>
          <p className="mt-2 break-all text-xs text-gray-500">
            Event ID: {alert.id}
          </p>
        </div>

        <span className="inline-flex w-fit items-center gap-2 rounded-full bg-red-500/10 px-3 py-1.5 text-xs font-semibold text-red-500">
          <AlertTriangle size={14} />
          {alert.state || 'UNKNOWN'}
        </span>
      </div>

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-gray-200 bg-white p-5 dark:border-white/10 dark:bg-[#172235]">
          <p className="text-sm text-gray-500">Fused Score</p>
          <p className="mt-2 text-2xl font-bold">
            {formatScore(alert.fused_score)}
          </p>
        </div>

        <div className="rounded-xl border border-gray-200 bg-white p-5 dark:border-white/10 dark:bg-[#172235]">
          <p className="flex items-center gap-2 text-sm text-gray-500">
            <CalendarClock size={16} />
            Alert Created
          </p>
          <p className="mt-2 text-sm font-semibold">
            {formatTimestamp(alert.created_at)}
          </p>
        </div>

        <div className="rounded-xl border border-gray-200 bg-white p-5 dark:border-white/10 dark:bg-[#172235]">
          <p className="text-sm text-gray-500">Source Event Time</p>
          <p className="mt-2 text-2xl font-bold">
            {formatSourceTime(alert.source_time_s)}
          </p>
        </div>

        <div className="rounded-xl border border-gray-200 bg-white p-5 dark:border-white/10 dark:bg-[#172235]">
          <p className="flex items-center gap-2 text-sm text-gray-500">
            <Film size={16} />
            Clip Status
          </p>
          <p className="mt-2 text-sm font-semibold capitalize">
            {clipStatus}
          </p>
        </div>
      </section>

      <section className="overflow-hidden rounded-xl border border-gray-200 bg-white dark:border-white/10 dark:bg-[#172235]">
        <div className="border-b border-gray-200 p-5 dark:border-white/10">
          <div className="flex items-center gap-2">
            <Video size={18} className="text-blue-500" />
            <h2 className="font-semibold">Event Recording</h2>
          </div>
          <p className="mt-1 text-xs text-gray-500">
            Saved footage associated with this confirmed event.
          </p>
        </div>

        {clipUrl && clipStatus === 'saved' ? (
          <div className="bg-black p-2 sm:p-4">
            <video
              key={clipUrl}
              className="mx-auto max-h-[600px] w-full rounded-lg"
              controls
              preload="metadata"
              src={clipUrl}
            >
              Your browser does not support HTML video playback.
            </video>
          </div>
        ) : (
          <div className="flex min-h-56 flex-col items-center justify-center px-6 py-10 text-center">
            {clipStatus === 'failed' ? (
              <CircleAlert size={30} className="text-red-500" />
            ) : (
              <Film size={30} className="text-gray-400" />
            )}
            <p className="mt-3 font-semibold">
              {clipStatus === 'saved'
                ? 'Clip path is unavailable'
                : clipStatusText[clipStatus] || 'Clip is not available yet'}
            </p>
            <p className="mt-1 max-w-md text-xs text-gray-500">
              {clipStatus === 'failed'
                ? 'The event was recorded, but the video clip could not be generated.'
                : 'The recording will be playable here once the event clip has been saved.'}
            </p>
          </div>
        )}
      </section>

      <section className="rounded-xl border border-gray-200 bg-white dark:border-white/10 dark:bg-[#172235]">
        <div className="border-b border-gray-200 p-5 dark:border-white/10">
          <h2 className="font-semibold">Model Predictions</h2>
          <p className="mt-1 text-xs text-gray-500">
            Calibrated model scores recorded for this event.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 p-5 md:grid-cols-3">
          {Object.entries(modelLabels).map(([key, label]) => (
            <div
              key={key}
              className="rounded-lg border border-gray-200 p-4 dark:border-white/10"
            >
              <p className="text-sm text-gray-500">{label}</p>
              <p className="mt-2 text-2xl font-bold">
                {formatScore(modelScores[key])}
              </p>
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}
