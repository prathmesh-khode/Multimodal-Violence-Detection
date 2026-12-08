
import { useEffect, useMemo, useState } from 'react'
import {
  Search,
  AlertTriangle,
  ShieldAlert,
  Clock3,
  RefreshCw,
  Video,
} from 'lucide-react'
import { fetchAlerts } from '../../../services/alertService'

const severityStyles = {
  DANGER: 'bg-red-500/10 text-red-500',
  WARNING: 'bg-orange-500/10 text-orange-500',
}

const clipStatusStyles = {
  saved: 'text-emerald-500',
  recording: 'text-blue-500',
  queued: 'text-blue-500',
  pending: 'text-amber-500',
  failed: 'text-red-500',
  not_available: 'text-gray-500',
}

function formatTimestamp(value) {
  if (!value) return 'Timestamp unavailable'

  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value

  return date.toLocaleString()
}

function formatScore(value) {
  return typeof value === 'number' && Number.isFinite(value)
    ? value.toFixed(2)
    : 'N/A'
}

export default function AlertsPage({ onSelectAlert }) {
  const [alerts, setAlerts] = useState([])
  const [filter, setFilter] = useState('All')
  const [search, setSearch] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [refreshKey, setRefreshKey] = useState(0)

  useEffect(() => {
    const controller = new AbortController()

    async function loadAlerts() {
      setLoading(true)
      setError('')

      try {
        const data = await fetchAlerts({ signal: controller.signal })
        setAlerts(data)
      } catch (err) {
        if (err.name !== 'AbortError') {
          setError(err.message || 'Unable to load alerts.')
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      }
    }

    loadAlerts()

    return () => controller.abort()
  }, [refreshKey])

  const filteredAlerts = useMemo(() => {
    const query = search.trim().toLowerCase()

    return alerts.filter(alert => {
      const matchesFilter =
        filter === 'All' || alert.state === filter

      const matchesSearch =
        !query ||
        String(alert.id || '').toLowerCase().includes(query) ||
        String(alert.state || '').toLowerCase().includes(query)

      return matchesFilter && matchesSearch
    })
  }, [alerts, filter, search])

  const warningCount = alerts.filter(
    alert => alert.state === 'WARNING'
  ).length

  const dangerCount = alerts.filter(
    alert => alert.state === 'DANGER'
  ).length

  const savedClipCount = alerts.filter(
    alert => alert.clip?.status === 'saved'
  ).length

  return (
    <div className="space-y-6 p-6 md:p-8">
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold">Alerts & Notifications</h1>
          <p className="mt-1 text-sm text-gray-500">
            Warning episodes and confirmed violence detection events.
          </p>
        </div>

        <button
          type="button"
          onClick={() => setRefreshKey(value => value + 1)}
          disabled={loading}
          className="inline-flex items-center justify-center gap-2 rounded-lg border border-gray-200 bg-white px-4 py-2.5 text-sm font-medium transition hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-60 dark:border-white/10 dark:bg-[#172235] dark:hover:bg-white/10"
        >
          <RefreshCw size={16} className={loading ? 'animate-spin' : ''} />
          Refresh
        </button>
      </div>

      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 xl:grid-cols-4">
        <SummaryCard
          title="Total Events"
          value={alerts.length}
          icon={<ShieldAlert className="text-blue-500" size={20} />}
        />

        <SummaryCard
          title="WARNING Episodes"
          value={warningCount}
          icon={<AlertTriangle className="text-orange-500" size={20} />}
        />

        <SummaryCard
          title="Confirmed DANGER"
          value={dangerCount}
          icon={<AlertTriangle className="text-red-500" size={20} />}
        />

        <SummaryCard
          title="Saved Clips"
          value={savedClipCount}
          icon={<Video className="text-emerald-500" size={20} />}
        />
      </div>

      <div className="flex flex-col justify-between gap-4 sm:flex-row">
        <div className="relative w-full sm:max-w-sm">
          <Search
            size={18}
            className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"
          />
          <input
            value={search}
            onChange={event => setSearch(event.target.value)}
            placeholder="Search by event ID or severity..."
            className="w-full rounded-lg border border-gray-200 bg-white py-2.5 pl-10 pr-4 text-sm outline-none focus:border-blue-500 dark:border-white/10 dark:bg-[#172235]"
          />
        </div>

        <div className="flex flex-wrap gap-2">
          {['All', 'WARNING', 'DANGER'].map(option => (
            <button
              key={option}
              type="button"
              onClick={() => setFilter(option)}
              className={`rounded-lg px-4 py-2 text-sm font-medium transition ${
                filter === option
                  ? 'bg-blue-600 text-white'
                  : 'border border-gray-200 bg-white text-gray-600 hover:bg-gray-100 dark:border-white/10 dark:bg-[#172235] dark:text-gray-300 dark:hover:bg-white/10'
              }`}
            >
              {option}
            </button>
          ))}
        </div>
      </div>

      <div className="overflow-hidden rounded-xl border border-gray-200 bg-white dark:border-white/10 dark:bg-[#172235]">
        <div className="border-b border-gray-200 p-5 dark:border-white/10">
          <h2 className="font-semibold">Detection Events</h2>
          <p className="mt-1 text-xs text-gray-500">
            {filteredAlerts.length} events displayed
          </p>
        </div>

        {error && (
          <div className="m-5 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-600 dark:border-red-500/20 dark:bg-red-500/10 dark:text-red-300">
            <p className="font-medium">Unable to load alerts</p>
            <p className="mt-1">{error}</p>
            <button
              type="button"
              onClick={() => setRefreshKey(value => value + 1)}
              className="mt-3 font-semibold underline underline-offset-2"
            >
              Try again
            </button>
          </div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-gray-50 text-gray-500 dark:bg-[#101827]">
              <tr>
                <th className="p-4">Event ID</th>
                <th className="p-4">Timestamp</th>
                <th className="p-4">Severity</th>
                <th className="p-4">Fused Score</th>
                <th className="p-4">Clip Status</th>
                <th className="p-4">Action</th>
              </tr>
            </thead>

            <tbody>
              {loading ? (
                <tr>
                  <td colSpan={6} className="p-10 text-center text-gray-500">
                    Loading events...
                  </td>
                </tr>
              ) : !error && filteredAlerts.length === 0 ? (
                <tr>
                  <td colSpan={6} className="p-10 text-center">
                    <ShieldAlert
                      className="mx-auto mb-3 text-gray-400"
                      size={28}
                    />
                    <p className="font-medium text-gray-700 dark:text-gray-200">
                      {alerts.length === 0
                        ? 'No detection events yet'
                        : 'No events match your filter'}
                    </p>
                    <p className="mt-1 text-xs text-gray-500">
                      WARNING episodes and confirmed DANGER events will appear
                      here when recorded by the detection system.
                    </p>
                  </td>
                </tr>
              ) : (
                filteredAlerts.map(alert => {
                  const clipStatus = alert.clip?.status || 'not_available'
                  const isWarning = alert.state === 'WARNING'

                  return (
                    <tr
                      key={alert.id}
                      className="border-t border-gray-200 dark:border-white/10"
                    >
                      <td className="p-4">
                        <p className="font-medium" title={alert.id}>
                          {String(alert.id).slice(0, 8)}
                        </p>
                        <p className="mt-1 text-xs text-gray-500">
                          {isWarning ? 'Warning episode' : 'Confirmed event'}
                        </p>
                        {isWarning && alert.sample_count > 0 && (
                          <p className="mt-1 text-xs text-gray-500">
                            {alert.sample_count} samples
                          </p>
                        )}
                      </td>

                      <td className="whitespace-nowrap p-4 text-gray-500">
                        <div className="flex items-start gap-2">
                          <Clock3 size={15} className="mt-0.5 shrink-0" />
                          <div>
                            <p>{formatTimestamp(alert.created_at)}</p>
                            {isWarning && alert.ended_at && (
                              <p className="mt-1 text-xs text-gray-400">
                                Until {formatTimestamp(alert.ended_at)}
                              </p>
                            )}
                          </div>
                        </div>
                      </td>

                      <td className="p-4">
                        <span
                          className={`rounded-full px-3 py-1 text-xs font-medium ${
                            severityStyles[alert.state] ||
                            'bg-gray-500/10 text-gray-500'
                          }`}
                        >
                          {alert.state || 'UNKNOWN'}
                        </span>
                      </td>

                      <td className="p-4 font-semibold">
                        {formatScore(alert.fused_score)}
                        {isWarning && (
                          <p className="mt-1 text-xs font-normal text-gray-500">
                            Peak score
                          </p>
                        )}
                      </td>

                      <td className="p-4">
                        <span
                          className={`text-xs font-medium capitalize ${
                            clipStatusStyles[clipStatus] || 'text-gray-500'
                          }`}
                        >
                          {clipStatus.replace('_', ' ')}
                        </span>
                      </td>

                      <td className="p-4">
                        <button
                          type="button"
                          onClick={() => onSelectAlert?.(alert)}
                          className="rounded-lg border border-gray-200 px-3 py-2 text-xs font-medium hover:bg-gray-100 dark:border-white/10 dark:hover:bg-white/10"
                        >
                          View Details
                        </button>
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}

function SummaryCard({ title, value, icon }) {
  return (
    <div className="rounded-xl border border-gray-200 bg-white p-5 dark:border-white/10 dark:bg-[#172235]">
      <div className="flex items-center justify-between">
        <p className="text-sm text-gray-500">{title}</p>
        {icon}
      </div>
      <p className="mt-3 text-3xl font-bold">{value}</p>
    </div>
  )
}
