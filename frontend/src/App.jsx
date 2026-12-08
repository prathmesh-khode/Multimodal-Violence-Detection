
import { useEffect, useState } from 'react'

import Sidebar from './components/layout/Sidebar'
import Topbar from './components/layout/Topbar'

import CameraManagement from './features/cameras/pages/CameraManagement'
import InferencePage from './features/monitoring/InferencePage'
import AlertsPage from './features/alerts/pages/AlertsPages'
import AlertDetailPage from './features/alerts/pages/AlertDetailPage'
import Dashboard from './features/dashboard/pages/Dashboard'

import { ThemeProvider, useTheme } from './context/ThemeContext'

function getRouteFromHash() {
  const hash = window.location.hash

  const alertMatch = hash.match(/^#\/alert\/([^/]+)$/)

  if (alertMatch) {
    return {
      page: '/alert-detail',
      alertId: decodeURIComponent(alertMatch[1]),
    }
  }

  const page = hash.replace('#', '')

  const validPages = [
    '/dashboard',
    '/cameras',
    '/alerts',
  ]

  return {
    page: validPages.includes(page) ? page : '/cameras',
    alertId: null,
  }
}

function AppContent() {
  const initialRoute = getRouteFromHash()

  const [activePage, setActivePage] = useState(initialRoute.page)
  const [activeCamera, setActiveCamera] = useState(null)
  const [activeAlertId, setActiveAlertId] = useState(initialRoute.alertId)

  const { theme } = useTheme()

  // Keep React state synchronized with browser navigation and refresh.
  useEffect(() => {
    const handleHashChange = () => {
      const route = getRouteFromHash()

      setActivePage(route.page)
      setActiveAlertId(route.alertId)
      setActiveCamera(null)
    }

    window.addEventListener('hashchange', handleHashChange)

    return () => {
      window.removeEventListener('hashchange', handleHashChange)
    }
  }, [])

  const navigate = page => {
    setActiveCamera(null)
    setActiveAlertId(null)
    setActivePage(page)

    window.location.hash = page
  }

  const openInference = camera => {
    setActiveCamera(camera)
    setActiveAlertId(null)
    setActivePage('/inference')
  }

  const backToCameras = () => {
    setActiveCamera(null)
    navigate('/cameras')
  }

  const openAlertDetails = alert => {
    const eventId = alert.id

    setActiveAlertId(eventId)
    setActivePage('/alert-detail')
    setActiveCamera(null)

    window.location.hash = `/alert/${encodeURIComponent(eventId)}`
  }

  const backToAlerts = () => {
    navigate('/alerts')
  }

  const isKnownPage = [
    '/dashboard',
    '/cameras',
    '/inference',
    '/alerts',
    '/alert-detail',
  ].includes(activePage)

  return (
    <div
      className={`min-h-screen flex ${
        theme === 'dark'
          ? 'bg-[#0b1220] text-white dark'
          : 'bg-gray-50 text-gray-900'
      }`}
    >
      <Sidebar
        activePage={activePage}
        onNavigate={navigate}
      />

      <main className="min-w-0 flex-1">
        <Topbar />

        {activePage === '/dashboard' && (
          <Dashboard onNavigate={navigate} />
        )}

        {activePage === '/cameras' && (
          <CameraManagement onSelectCamera={openInference} />
        )}

        {activePage === '/alerts' && (
          <AlertsPage onSelectAlert={openAlertDetails} />
        )}

        {activePage === '/alert-detail' && activeAlertId && (
          <AlertDetailPage
            eventId={activeAlertId}
            onBack={backToAlerts}
          />
        )}

        {activePage === '/inference' && activeCamera && (
          <InferencePage
            camera={activeCamera}
            onBack={backToCameras}
          />
        )}

        {!isKnownPage && (
          <div className="p-8">
            <h1 className="text-2xl font-bold">Coming soon</h1>
            <p className="mt-2 text-gray-500">
              This section will be developed in a later phase.
            </p>
          </div>
        )}
      </main>
    </div>
  )
}

export default function App() {
  return (
    <ThemeProvider>
      <AppContent />
    </ThemeProvider>
  )
}
