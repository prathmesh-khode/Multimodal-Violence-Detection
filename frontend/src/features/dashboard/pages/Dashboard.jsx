
import { useEffect, useMemo, useState } from 'react'
import {
    Activity,
    AlertTriangle,
    ArrowRight,
    Camera,
    Clock3,
    RefreshCw,
    Server,
    ShieldAlert,
    Video,
} from 'lucide-react'

import { fetchAlerts } from '../../../services/alertService.js'
import { fetchCameras } from '../../../services/cameraService.js'

const API_BASE_URL = (
    import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/$/, '')

function formatDate(value) {
    if (!value) return 'Unavailable'

    const date = new Date(value)

    return Number.isNaN(date.getTime())
        ? value
        : date.toLocaleString()
}

function SummaryCard({ title, value, description, icon: Icon, color }) {
    return (
        <div className="rounded-xl border border-gray-200 bg-white p-5 dark:border-white/10 dark:bg-[#172235]">
            <div className="flex items-center justify-between">
                <p className="text-sm text-gray-500">{title}</p>

                <div className={`rounded-lg bg-gray-100 p-2 dark:bg-white/5 ${color}`}>
                    <Icon size={20} />
                </div>
            </div>

            <p className="mt-4 text-3xl font-bold">{value}</p>

            <p className="mt-1 text-xs text-gray-500">{description}</p>
        </div>
    )
}

function ActivityChart({ events }) {
    const chartData = useMemo(() => {
        const today = new Date()
        const days = []

        for (let offset = 6; offset >= 0; offset -= 1) {
            const date = new Date(today)
            date.setHours(0, 0, 0, 0)
            date.setDate(today.getDate() - offset)

            days.push({
                key: date.toDateString(),
                label: date.toLocaleDateString('en-IN', {
                    weekday: 'short',
                }),
                count: 0,
            })
        }

        events.forEach(event => {
            const date = new Date(event.created_at)

            if (Number.isNaN(date.getTime())) return

            const day = days.find(
                item => item.key === date.toDateString()
            )

            if (day) day.count += 1
        })

        return days
    }, [events])

    const maxCount = Math.max(...chartData.map(day => day.count), 1)

    return (
        <div className="flex h-56 items-end justify-between gap-3 pt-6">
            {chartData.map(day => (
                <div
                    key={day.key}
                    className="flex h-full flex-1 flex-col items-center justify-end gap-2"
                >
                    <span className="text-xs text-gray-500">
                        {day.count}
                    </span>

                    <div className="flex h-full w-full items-end justify-center">
                        <div
                            className="w-full max-w-10 rounded-t-md bg-blue-600 transition-all"
                            style={{
                                height: `${Math.max(
                                    (day.count / maxCount) * 100,
                                    3
                                )}%`,
                                opacity: day.count === 0 ? 0.2 : 1,
                            }}
                        />
                    </div>

                    <span className="text-xs text-gray-500">
                        {day.label}
                    </span>
                </div>
            ))}
        </div>
    )
}

export default function Dashboard({ onNavigate }) {
    const [events, setEvents] = useState([])
    const [cameras, setCameras] = useState([])

    const [refreshKey, setRefreshKey] = useState(0)
    const [backendOnline, setBackendOnline] = useState(null)

    const [loading, setLoading] = useState(true)
    const [refreshing, setRefreshing] = useState(false)

    const [alertsError, setAlertsError] = useState('')
    const [camerasError, setCamerasError] = useState('')

    useEffect(() => {
        let cancelled = false

        async function loadDashboard() {
            setRefreshing(true)

            const [healthResult, alertsResult, camerasResult] =
                await Promise.allSettled([
                    fetch(`${API_BASE_URL}/api/health`).then(response => {
                        if (!response.ok) {
                            throw new Error('Backend health check failed.')
                        }

                        return response.json()
                    }),
                    fetchAlerts(),
                    fetchCameras(),
                ])

            if (cancelled) return

            // Backend health
            setBackendOnline(healthResult.status === 'fulfilled')

            // Confirmed alert events
            if (alertsResult.status === 'fulfilled') {
                setEvents(alertsResult.value)
                setAlertsError('')
            } else {
                setAlertsError(
                    alertsResult.reason?.message || 'Unable to load alerts.'
                )
            }

            // Registered cameras
            if (camerasResult.status === 'fulfilled') {
                setCameras(camerasResult.value)
                setCamerasError('')
            } else {
                setCamerasError(
                    camerasResult.reason?.message || 'Unable to load cameras.'
                )
            }

            setLoading(false)
            setRefreshing(false)
        }

        loadDashboard()

        const intervalId = setInterval(loadDashboard, 15000)

        return () => {
            cancelled = true
            clearInterval(intervalId)
        }
    }, [refreshKey])

    const savedClips = events.filter(
        event => event.clip?.status === 'saved'
    ).length

    const pendingClips = events.filter(event =>
        ['pending', 'recording', 'queued'].includes(event.clip?.status)
    ).length

    const dangerEvents = events.filter(
        event => event.state === 'DANGER'
    ).length

    const recentEvents = [...events]
        .sort(
            (a, b) =>
                new Date(b.created_at).getTime() -
                new Date(a.created_at).getTime()
        )
        .slice(0, 5)

    const dashboardError = alertsError || camerasError

    return (
        <div className="space-y-6 p-6 md:p-8">

            {/* Page heading */}
            <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
                <div>
                    <h1 className="text-2xl font-bold">Dashboard</h1>

                    <p className="mt-1 text-sm text-gray-500">
                        Overview of your violence detection and monitoring system.
                    </p>
                </div>

                <div className="flex items-center gap-2 text-xs text-gray-500">
                    <span
                        className={`h-2.5 w-2.5 rounded-full ${
                            backendOnline === true
                                ? 'bg-emerald-500'
                                : backendOnline === false
                                    ? 'bg-red-500'
                                    : 'bg-gray-400'
                        }`}
                    />

                    {backendOnline === true
                        ? 'Backend Connected'
                        : backendOnline === false
                            ? 'Backend Unavailable'
                            : 'Checking backend...'}
                </div>
            </div>

            {/* Summary cards */}
            <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 xl:grid-cols-5">

                <SummaryCard
                    title="Registered Cameras"
                    value={loading || camerasError ? '—' : cameras.length}
                    description="Configured camera sources"
                    icon={Camera}
                    color="text-cyan-500"
                />

                <SummaryCard
                    title="Confirmed Events"
                    value={loading || alertsError ? '—' : events.length}
                    description="Total dispatched alerts"
                    icon={ShieldAlert}
                    color="text-blue-500"
                />

                <SummaryCard
                    title="High Severity"
                    value={loading || alertsError ? '—' : dangerEvents}
                    description="Confirmed DANGER events"
                    icon={AlertTriangle}
                    color="text-red-500"
                />

                <SummaryCard
                    title="Saved Clips"
                    value={loading || alertsError ? '—' : savedClips}
                    description="Event recordings available"
                    icon={Video}
                    color="text-emerald-500"
                />

                <SummaryCard
                    title="Pending Clips"
                    value={loading || alertsError ? '—' : pendingClips}
                    description="Waiting for clip processing"
                    icon={Clock3}
                    color="text-amber-500"
                />
            </div>

            {/* Activity and system status */}
            <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">

                {/* Detection activity */}
                <section className="rounded-xl border border-gray-200 bg-white p-5 dark:border-white/10 dark:bg-[#172235] xl:col-span-2">
                    <div className="flex items-center justify-between">
                        <div>
                            <h2 className="font-semibold">
                                Detection Activity
                            </h2>

                            <p className="mt-1 text-xs text-gray-500">
                                Confirmed events during the last seven days
                            </p>
                        </div>

                        <Activity size={20} className="text-blue-500" />
                    </div>

                    {loading ? (
                        <div className="flex h-56 items-center justify-center text-sm text-gray-500">
                            Loading activity...
                        </div>
                    ) : (
                        <>
                            <ActivityChart events={events} />

                            {events.length === 0 && (
                                <p className="mt-2 text-center text-xs text-gray-500">
                                    No confirmed detection activity recorded yet.
                                </p>
                            )}
                        </>
                    )}
                </section>

                {/* System status */}
                <section className="rounded-xl border border-gray-200 bg-white p-5 dark:border-white/10 dark:bg-[#172235]">
                    <div className="flex items-center justify-between">
                        <h2 className="font-semibold">System Status</h2>
                        <Server size={20} className="text-blue-500" />
                    </div>

                    <div className="mt-5 space-y-4">

                        <div className="flex items-center justify-between">
                            <span className="text-sm text-gray-500">
                                Backend API
                            </span>

                            <span className={`text-xs font-semibold ${
                                backendOnline
                                    ? 'text-emerald-500'
                                    : backendOnline === false
                                        ? 'text-red-500'
                                        : 'text-gray-500'
                            }`}>
                                {backendOnline === null
                                    ? 'Checking'
                                    : backendOnline
                                        ? 'Online'
                                        : 'Offline'}
                            </span>
                        </div>

                        <div className="flex items-center justify-between">
                            <span className="text-sm text-gray-500">
                                Alert Service
                            </span>

                            <span className={`text-xs font-semibold ${
                                alertsError
                                    ? 'text-red-500'
                                    : loading
                                        ? 'text-gray-500'
                                        : 'text-emerald-500'
                            }`}>
                                {loading
                                    ? 'Checking'
                                    : alertsError
                                        ? 'Unavailable'
                                        : 'Connected'}
                            </span>
                        </div>

                        <div className="flex items-center justify-between">
                            <span className="text-sm text-gray-500">
                                Camera Service
                            </span>

                            <span className={`text-xs font-semibold ${
                                camerasError
                                    ? 'text-red-500'
                                    : loading
                                        ? 'text-gray-500'
                                        : 'text-emerald-500'
                            }`}>
                                {loading
                                    ? 'Checking'
                                    : camerasError
                                        ? 'Unavailable'
                                        : 'Connected'}
                            </span>
                        </div>

                        <div className="border-t border-gray-200 pt-4 dark:border-white/10">
                            <p className="text-xs leading-5 text-gray-500">
                                Dashboard data refreshes automatically every
                                15 seconds. Live inference and camera health
                                are not yet connected to this dashboard.
                            </p>
                        </div>
                    </div>
                </section>
            </div>

            {/* Recent events */}
            <section className="overflow-hidden rounded-xl border border-gray-200 bg-white dark:border-white/10 dark:bg-[#172235]">
                <div className="flex items-center justify-between border-b border-gray-200 p-5 dark:border-white/10">
                    <div>
                        <h2 className="font-semibold">
                            Recent Detection Events
                        </h2>

                        <p className="mt-1 text-xs text-gray-500">
                            Latest confirmed alerts from the system
                        </p>
                    </div>

                    <button
                        type="button"
                        onClick={() => onNavigate('/alerts')}
                        className="flex items-center gap-2 text-sm font-medium text-blue-500 hover:text-blue-600"
                    >
                        View all
                        <ArrowRight size={16} />
                    </button>
                </div>

                {dashboardError && (
                    <div className="border-b border-red-200 bg-red-50 px-5 py-3 text-sm text-red-600 dark:border-red-500/20 dark:bg-red-500/10 dark:text-red-300">
                        {dashboardError}
                    </div>
                )}

                {loading ? (
                    <div className="p-10 text-center text-sm text-gray-500">
                        Loading recent events...
                    </div>
                ) : recentEvents.length === 0 ? (
                    <div className="flex flex-col items-center justify-center px-5 py-12 text-center">
                        <ShieldAlert size={30} className="text-gray-400" />

                        <p className="mt-3 font-semibold">
                            No confirmed events yet
                        </p>

                        <p className="mt-1 text-xs text-gray-500">
                            Confirmed detection alerts will appear here.
                        </p>
                    </div>
                ) : (
                    <div className="divide-y divide-gray-200 dark:divide-white/10">
                        {recentEvents.map(event => (
                            <div
                                key={event.id}
                                className="flex flex-col justify-between gap-3 p-5 sm:flex-row sm:items-center"
                            >
                                <div className="min-w-0">
                                    <p className="truncate text-sm font-semibold">
                                        {event.id}
                                    </p>

                                    <p className="mt-1 text-xs text-gray-500">
                                        {formatDate(event.created_at)}
                                    </p>
                                </div>

                                <div className="flex items-center gap-5">
                                    <span className="rounded-full bg-red-500/10 px-3 py-1 text-xs font-semibold text-red-500">
                                        {event.state}
                                    </span>

                                    <span className="text-sm font-semibold">
                                        {typeof event.fused_score === 'number'
                                            ? event.fused_score.toFixed(3)
                                            : '—'}
                                    </span>
                                </div>
                            </div>
                        ))}
                    </div>
                )}
            </section>

            {/* Footer actions */}
            <div className="flex flex-wrap items-center justify-between gap-3">
                <p className="text-xs text-gray-500">
                    {dashboardError
                        ? 'Some dashboard data could not be loaded.'
                        : 'Dashboard information is sourced from the backend API.'}
                </p>

                <button
                    type="button"
                    onClick={() => setRefreshKey(value => value + 1)}
                    disabled={refreshing}
                    className="flex items-center gap-2 rounded-lg border border-gray-200 px-4 py-2 text-sm font-medium hover:bg-gray-100 disabled:opacity-50 dark:border-white/10 dark:hover:bg-white/5"
                >
                    <RefreshCw
                        size={15}
                        className={refreshing ? 'animate-spin' : ''}
                    />

                    {refreshing ? 'Refreshing...' : 'Refresh'}
                </button>
            </div>
        </div>
    )
}
