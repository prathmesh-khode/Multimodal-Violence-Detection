
import {
  Camera,
  LayoutDashboard,
  Activity,
  Bell,
  BarChart3,
  Settings,
  Shield,
} from 'lucide-react'

const navigation = [
  { label: 'Camera Management', icon: Camera, path: '/cameras' },
  { label: 'Dashboard', icon: LayoutDashboard, path: '/dashboard' },
  { label: 'Alerts', icon: Bell, path: '/alerts' },
]

export default function Sidebar({ activePage, onNavigate }) {
  return (
    <aside className="w-64 min-h-screen border-r border-white/10 bg-[#101827] text-white flex flex-col">
      <div className="h-20 flex items-center gap-3 px-6 border-b border-white/10">
        <div className="bg-blue-600 p-2 rounded-lg">
          <Shield size={23} />
        </div>
        <div>
          <h1 className="font-bold text-lg">Violence AI</h1>
          <p className="text-xs text-gray-400">Violence Detection System</p>
        </div>
      </div>

      <div className="px-4 py-6">
        <p className="text-xs uppercase tracking-wider text-gray-500 px-3 mb-3">
          Workspace
        </p>

        <nav className="space-y-1">
          {navigation.map(item => {
            const Icon = item.icon
            const active = activePage === item.path

            return (
              <button
                key={item.path}
                onClick={() => onNavigate(item.path)}
                className={`w-full flex items-center gap-3 px-3 py-3 rounded-lg text-sm transition ${
                  active
                    ? 'bg-blue-600 text-white'
                    : 'text-gray-400 hover:bg-white/5 hover:text-white'
                }`}
              >
                <Icon size={19} />
                {item.label}
              </button>
            )
          })}
        </nav>
      </div>

      <div className="mt-auto p-4 border-t border-white/10">
        <button
          onClick={() => onNavigate('/settings')}
          className="flex items-center gap-3 px-3 py-3 text-sm text-gray-400 hover:text-white"
        >
          <Settings size={19} />
          Settings
        </button>
      </div>
    </aside>
  )
}
