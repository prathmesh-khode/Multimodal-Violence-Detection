import { useEffect, useRef, useState } from 'react'
import {
    ArrowLeft,
    Video,
    Activity,
    Clock3,
    Wifi,
    WifiOff,
    Camera,
    Server,
    ShieldAlert,
    Play,
    Square,
    Loader2,
} from 'lucide-react'

import { fetchAlerts } from '../../services/alertService.js'
import {
    startMonitoring,
    stopMonitoring,
    fetchMonitoringStatus,
    streamUrl,
    eventsUrl,
} from '../../services/monitoringService.js'

function formatDate(value) {
    if (!value) return 'Unavailable'

    const date = new Date(value)

    return Number.isNaN(date.getTime())
        ? value
        : date.toLocaleString()
}

function StatusRow({ label, value, color = 'text-gray-500' }) {
    return (
        <div className="flex items-center justify-between gap-3">
            <span className="text-sm text-gray-500">{label}</span>
            <span className={`text-xs font-semibold ${color}`}>
                {value}
            </span>
        </div>
    )
}

const MODELS = [
    { key: 'dl', name: 'DL — Video (R3D-18)', description: 'Video analysis' },
    { key: 'ast', name: 'AST — Audio', description: 'Audio analysis' },
    { key: 'ml', name: 'ML — Classical', description: 'Classical feature analysis' },
]

const STATE_COLOR = {
    running: 'text-emerald-500',
    streaming: 'text-emerald-500',
    flowing: 'text-emerald-500',
    active: 'text-emerald-500',
    starting: 'text-amber-500',
    connecting: 'text-amber-500',
    waiting: 'text-amber-500',
    stale: 'text-amber-500',
    error: 'text-red-500',
    stopped: 'text-gray-500',
    disabled: 'text-gray-500',
}

function scoreColor(v) {
    if (typeof v !== 'number') return 'text-gray-400'
    if (v >= 0.7) return 'text-red-500'
    if (v >= 0.4) return 'text-amber-500'
    return 'text-emerald-500'
}

function fmtScore(v) {
    return typeof v === 'number' ? v.toFixed(3) : '—'
}

export default function InferencePage({ camera, onBack }) {
    const [events, setEvents] = useState([])
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState('')

    const [monitor, setMonitor] = useState({ state: 'stopped' })
    const [live, setLive] = useState(null)
    const [busy, setBusy] = useState(false)
    const [actionError, setActionError] = useState('')
    const [streamKey, setStreamKey] = useState(0)
    const [streamFailed, setStreamFailed] = useState(false)
    const runtimeDown = useRef(false)

    const cameraId = camera?.id

    // Detection events (existing behaviour)
    useEffect(() => {
        let cancelled = false

        async function loadAlerts() {
            try {
                const data = await fetchAlerts()

                if (!cancelled) {
                    setEvents(data)
                    setError('')
                }
            } catch (err) {
                if (!cancelled) {
                    setError(
                        err.response?.data?.detail ||
                        err.message ||
                        'Unable to load detection events.'
                    )
                }
            } finally {
                if (!cancelled) {
                    setLoading(false)
                }
            }
        }

        loadAlerts()

        const intervalId = setInterval(loadAlerts, 15000)

        return () => {
            cancelled = true
            clearInterval(intervalId)
        }
    }, [])

    // Monitoring status polling
    useEffect(() => {
        if (cameraId == null) return undefined
        let cancelled = false

        async function poll() {
            try {
                const status = await fetchMonitoringStatus(cameraId)
                if (!cancelled) {
                    runtimeDown.current = false
                    setMonitor(status)
                }
            } catch (err) {
                if (!cancelled) {
                    runtimeDown.current = true
                    setMonitor({ state: 'unreachable', error: err.message })
                }
            }
        }

        poll()
        const id = setInterval(poll, 2000)

        return () => {
            cancelled = true
            clearInterval(id)
        }
    }, [cameraId])

    const isActive = monitor.state === 'running' || monitor.state === 'starting'

    // Live results (SSE)
    useEffect(() => {
        if (cameraId == null || !isActive) {
            setLive(null)
            return undefined
        }

        const source = new EventSource(eventsUrl(cameraId))
        source.onmessage = msg => {
            try {
                setLive(JSON.parse(msg.data))
            } catch {
                /* ignore malformed frame */
            }
        }

        return () => source.close()
    }, [cameraId, isActive])

    async function handleStart() {
        setBusy(true)
        setActionError('')
        try {
            const status = await startMonitoring(cameraId)
            setMonitor(status)
            setStreamFailed(false)
            setStreamKey(k => k + 1)
        } catch (err) {
            setActionError(err.message || 'Unable to start monitoring.')
        } finally {
            setBusy(false)
        }
    }

    async function handleStop() {
        setBusy(true)
        setActionError('')
        try {
            const status = await stopMonitoring(cameraId)
            setMonitor(status)
            setLive(null)
        } catch (err) {
            setActionError(err.message || 'Unable to stop monitoring.')
        } finally {
            setBusy(false)
        }
    }

    if (!camera) {
        return (
            <div className="p-8">
                <button
                    onClick={onBack}
                    className="flex items-center gap-2 text-sm text-blue-500"
                >
                    <ArrowLeft size={18} />
                    Back to cameras
                </button>

                <p className="mt-6 text-gray-500">
                    No camera selected.
                </p>
            </div>
        )
    }

    const sourceType = camera.sourceType || camera.source_type || 'unknown'

    // Only this camera's events (events recorded before camera IDs existed are excluded)
    const cameraEvents = events.filter(event => event.camera_id === camera.id)

    const recentEvents = [...cameraEvents]
        .sort(
            (a, b) =>
                new Date(b.created_at).getTime() -
                new Date(a.created_at).getTime()
        )
        .slice(0, 5)

    const savedClips = cameraEvents.filter(
        event => event.clip?.status === 'saved'
    ).length

    const pendingClips = cameraEvents.filter(event =>
        ['pending', 'recording', 'queued'].includes(event.clip?.status)
    ).length

    const unreachable = monitor.state === 'unreachable'
    const videoStatus = monitor.video?.status || (isActive ? 'connecting' : 'stopped')
    const showVideo = isActive && videoStatus !== 'connecting' && !streamFailed
    const detection = live?.state
    const alerting = detection === 'DANGER'

    const modelStates = Object.values(monitor.models || {}).map(m => m.state)
    const inferenceLabel = !isActive
        ? 'Not Started'
        : modelStates.includes('running') ? 'Running' : 'Waiting'

    const fusionLabel = !isActive
        ? 'Not Started'
        : monitor.fusion?.fusion_events > 0 ? 'Active' : 'Waiting'

    const badge = unreachable
        ? { text: 'Runtime Offline', cls: 'bg-red-500/10 text-red-500', Icon: WifiOff }
        : isActive && videoStatus !== 'connecting'
            ? { text: 'Monitoring', cls: 'bg-emerald-500/10 text-emerald-500', Icon: Wifi }
            : isActive
                ? { text: 'Connecting…', cls: 'bg-amber-500/10 text-amber-500', Icon: Wifi }
                : monitor.state === 'error'
                    ? { text: 'Error', cls: 'bg-red-500/10 text-red-500', Icon: WifiOff }
                    : { text: 'Not Monitoring', cls: 'bg-amber-500/10 text-amber-500', Icon: Wifi }

    return (
        <div className="space-y-6 p-6 md:p-8">

            {/* Page header */}
            <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="flex items-center gap-3">
                    <button
                        onClick={onBack}
                        className="rounded-lg border border-gray-200 p-2 hover:bg-gray-100 dark:border-white/10 dark:hover:bg-white/10"
                        title="Back to cameras"
                    >
                        <ArrowLeft size={19} />
                    </button>

                    <div>
                        <h1 className="text-2xl font-bold">
                            Live Monitoring
                        </h1>

                        <p className="mt-1 text-sm text-gray-500">
                            {camera.name}
                            {camera.location ? ` · ${camera.location}` : ''}
                        </p>
                    </div>
                </div>

                <div className="flex items-center gap-3">
                    <div className={`flex items-center gap-2 rounded-full px-3 py-2 text-sm font-medium ${badge.cls}`}>
                        <badge.Icon size={16} />
                        {badge.text}
                    </div>

                    {isActive ? (
                        <button
                            onClick={handleStop}
                            disabled={busy}
                            className="flex items-center gap-2 rounded-lg bg-red-500 px-4 py-2 text-sm font-medium text-white hover:bg-red-600 disabled:opacity-60"
                        >
                            {busy ? <Loader2 size={16} className="animate-spin" /> : <Square size={16} />}
                            Stop Monitoring
                        </button>
                    ) : (
                        <button
                            onClick={handleStart}
                            disabled={busy || unreachable || camera.enabled === false}
                            className="flex items-center gap-2 rounded-lg bg-blue-500 px-4 py-2 text-sm font-medium text-white hover:bg-blue-600 disabled:opacity-60"
                            title={camera.enabled === false ? 'Camera is disabled' : undefined}
                        >
                            {busy ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />}
                            Start Monitoring
                        </button>
                    )}
                </div>
            </div>

            {(actionError || monitor.error) && (
                <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-600 dark:border-red-500/20 dark:bg-red-500/10 dark:text-red-300">
                    {actionError || monitor.error}
                </div>
            )}

            {/* Camera feed and status */}
            <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">

                {/* Camera feed */}
                <section className="overflow-hidden rounded-xl border border-gray-200 bg-white dark:border-white/10 dark:bg-[#172235] xl:col-span-2">
                    <div className="flex items-center justify-between border-b border-gray-200 p-4 dark:border-white/10">
                        <div className="flex items-center gap-2">
                            <Video size={18} className="text-blue-500" />
                            <h2 className="font-semibold">Camera Feed</h2>
                        </div>

                        <span className={`rounded-full px-3 py-1 text-xs font-medium ${alerting ? 'bg-red-500/10 text-red-500' : 'bg-gray-100 text-gray-500 dark:bg-white/5'}`}>
                            {alerting
                                ? 'VIOLENCE DETECTED'
                                : showVideo
                                    ? `Live${detection ? ` · ${detection}` : ''}`
                                    : isActive ? 'Connecting' : 'Not Monitoring'}
                        </span>
                    </div>

                    <div className={`relative flex aspect-video items-center justify-center bg-[#080d17] ${alerting ? 'ring-4 ring-inset ring-red-500' : ''}`}>
                        {showVideo ? (
                            <img
                                key={streamKey}
                                src={streamUrl(cameraId, streamKey)}
                                alt={`${camera.name} live feed`}
                                className="h-full w-full object-contain"
                                onError={() => setStreamFailed(true)}
                            />
                        ) : (
                            <div className="max-w-sm px-5 text-center text-gray-400">
                                {isActive
                                    ? <Loader2 size={44} className="mx-auto mb-3 animate-spin opacity-50" />
                                    : <Video size={44} className="mx-auto mb-3 opacity-50" />}

                                <p className="font-medium">
                                    {isActive
                                        ? 'Connecting to camera…'
                                        : unreachable
                                            ? 'Monitoring runtime is offline'
                                            : 'Monitoring is stopped'}
                                </p>

                                <p className="mt-2 text-xs leading-5 text-gray-500">
                                    {isActive
                                        ? 'Waiting for the first frames from the stream.'
                                        : unreachable
                                            ? 'Start the integration runtime service, then try again.'
                                            : 'Click Start Monitoring to begin live video and violence detection.'}
                                </p>

                                {streamFailed && isActive && (
                                    <button
                                        onClick={() => { setStreamFailed(false); setStreamKey(k => k + 1) }}
                                        className="mt-3 text-xs text-blue-500"
                                    >
                                        Retry video
                                    </button>
                                )}
                            </div>
                        )}
                    </div>
                </section>

                {/* Camera information */}
                <div className="flex flex-col gap-5">

                    <section className="rounded-xl border border-gray-200 bg-white p-5 dark:border-white/10 dark:bg-[#172235]">
                        <div className="flex items-center gap-2">
                            <Camera size={18} className="text-blue-500" />
                            <h2 className="font-semibold">
                                Camera Information
                            </h2>
                        </div>

                        <div className="mt-5 space-y-4">
                            <StatusRow
                                label="Camera Name"
                                value={camera.name}
                            />

                            <StatusRow
                                label="Source Type"
                                value={sourceType.toUpperCase()}
                            />

                            <StatusRow
                                label="Configuration"
                                value={camera.enabled ? 'Enabled' : 'Disabled'}
                                color={
                                    camera.enabled
                                        ? 'text-emerald-500'
                                        : 'text-red-500'
                                }
                            />

                            <StatusRow
                                label="Connection"
                                value={videoStatus}
                                color={STATE_COLOR[videoStatus] || 'text-gray-500'}
                            />
                        </div>
                    </section>

                    <section className="rounded-xl border border-gray-200 bg-white p-5 dark:border-white/10 dark:bg-[#172235]">
                        <div className="flex items-center gap-2">
                            <Server size={18} className="text-blue-500" />
                            <h2 className="font-semibold">
                                Monitoring Status
                            </h2>
                        </div>

                        <div className="mt-5 space-y-4">
                            <StatusRow
                                label="Camera Stream"
                                value={videoStatus}
                                color={STATE_COLOR[videoStatus] || 'text-gray-500'}
                            />

                            <StatusRow
                                label="Audio"
                                value={monitor.audio?.status || 'disabled'}
                                color={STATE_COLOR[monitor.audio?.status] || 'text-gray-500'}
                            />

                            <StatusRow
                                label="Model Inference"
                                value={inferenceLabel}
                                color={inferenceLabel === 'Running' ? 'text-emerald-500' : 'text-gray-500'}
                            />

                            <StatusRow
                                label="Score Fusion"
                                value={fusionLabel}
                                color={fusionLabel === 'Active' ? 'text-emerald-500' : 'text-gray-500'}
                            />

                            <StatusRow
                                label="Fused Score (smoothed)"
                                value={fmtScore(live?.smoothed)}
                                color={scoreColor(live?.smoothed)}
                            />
                        </div>
                    </section>
                </div>
            </div>

            {/* Model predictions */}
            <section>
                <div className="mb-4">
                    <h2 className="text-lg font-semibold">
                        Model Predictions
                    </h2>

                    <p className="text-sm text-gray-500">
                        {live
                            ? 'Calibrated per-model scores from the latest fused update.'
                            : 'Runtime model scores appear here while monitoring is running.'}
                    </p>
                </div>

                <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
                    {MODELS.map(model => {
                        const score = live?.components?.[model.key]
                        const mstate = monitor.models?.[model.key]?.state
                        const inFusion = live?.weights_used?.includes(model.key)

                        return (
                            <div
                                key={model.key}
                                className="rounded-xl border border-gray-200 bg-white p-5 dark:border-white/10 dark:bg-[#172235]"
                            >
                                <div className="flex items-center justify-between">
                                    <p className="text-sm font-medium">
                                        {model.name}
                                    </p>

                                    <Activity
                                        size={19}
                                        className={scoreColor(score)}
                                    />
                                </div>

                                <p className={`mt-4 text-2xl font-bold ${scoreColor(score)}`}>
                                    {fmtScore(score)}
                                </p>

                                <p className="mt-1 text-xs text-gray-500">
                                    {model.description} ·{' '}
                                    {typeof score === 'number'
                                        ? (inFusion ? 'in fused score' : 'not in this fusion')
                                        : (mstate && mstate !== 'stopped' ? mstate : 'Awaiting inference')}
                                </p>
                            </div>
                        )
                    })}
                </div>
            </section>

            {/* System statistics */}
            <div className="grid grid-cols-1 gap-5 md:grid-cols-3">

                <div className="rounded-xl border border-gray-200 bg-white p-5 dark:border-white/10 dark:bg-[#172235]">
                    <div className="flex items-center gap-2 text-gray-500">
                        <ShieldAlert size={18} />
                        <p className="text-sm">Confirmed Events</p>
                    </div>

                    <p className="mt-3 text-3xl font-bold">
                        {loading ? '—' : cameraEvents.length}
                    </p>
                </div>

                <div className="rounded-xl border border-gray-200 bg-white p-5 dark:border-white/10 dark:bg-[#172235]">
                    <div className="flex items-center gap-2 text-gray-500">
                        <Video size={18} />
                        <p className="text-sm">Saved Clips</p>
                    </div>

                    <p className="mt-3 text-3xl font-bold">
                        {loading ? '—' : savedClips}
                    </p>
                </div>

                <div className="rounded-xl border border-gray-200 bg-white p-5 dark:border-white/10 dark:bg-[#172235]">
                    <div className="flex items-center gap-2 text-gray-500">
                        <Clock3 size={18} />
                        <p className="text-sm">Pending Clips</p>
                    </div>

                    <p className="mt-3 text-3xl font-bold">
                        {loading ? '—' : pendingClips}
                    </p>
                </div>
            </div>

            {/* Recent system events */}
            <section className="overflow-hidden rounded-xl border border-gray-200 bg-white dark:border-white/10 dark:bg-[#172235]">
                <div className="border-b border-gray-200 p-5 dark:border-white/10">
                    <h2 className="font-semibold">
                        Recent Detection Events
                    </h2>

                    <p className="mt-1 text-sm text-gray-500">
                        Latest confirmed events recorded by the system
                    </p>
                </div>

                {error && (
                    <div className="border-b border-red-200 bg-red-50 px-5 py-3 text-sm text-red-600 dark:border-red-500/20 dark:bg-red-500/10 dark:text-red-300">
                        {error}
                    </div>
                )}

                {loading ? (
                    <div className="p-10 text-center text-sm text-gray-500">
                        Loading events...
                    </div>
                ) : recentEvents.length === 0 ? (
                    <div className="flex flex-col items-center justify-center px-5 py-12 text-center">
                        <ShieldAlert size={30} className="text-gray-400" />

                        <p className="mt-3 font-semibold">
                            No confirmed events yet
                        </p>

                        <p className="mt-1 text-xs text-gray-500">
                            Confirmed system alerts will appear here.
                        </p>
                    </div>
                ) : (
                    <div className="overflow-x-auto">
                        <table className="w-full text-left text-sm">
                            <thead className="bg-gray-50 text-gray-500 dark:bg-[#101827]">
                                <tr>
                                    <th className="p-4">Event ID</th>
                                    <th className="p-4">Time</th>
                                    <th className="p-4">Detection State</th>
                                    <th className="p-4">Fused Score</th>
                                </tr>
                            </thead>

                            <tbody>
                                {recentEvents.map(event => (
                                    <tr
                                        key={event.id}
                                        className="border-t border-gray-200 dark:border-white/10"
                                    >
                                        <td className="max-w-48 truncate p-4 font-medium">
                                            {event.id}
                                        </td>

                                        <td className="whitespace-nowrap p-4">
                                            {formatDate(event.created_at)}
                                        </td>

                                        <td className="p-4">
                                            <span className="rounded-full bg-red-500/10 px-3 py-1 text-xs font-medium text-red-500">
                                                {event.state}
                                            </span>
                                        </td>

                                        <td className="p-4 font-medium">
                                            {typeof event.fused_score === 'number'
                                                ? event.fused_score.toFixed(3)
                                                : '—'}
                                        </td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                )}
            </section>

            <p className="text-xs leading-5 text-gray-500">
                Live video and model scores come from the monitoring runtime.
                Events shown are for this camera only.
            </p>
        </div>
    )
}