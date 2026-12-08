
import { Bell, Sun, Moon } from 'lucide-react'
import { useTheme } from '../../context/ThemeContext'

export default function Topbar() {
  const { theme, toggleTheme } = useTheme()

  return (
    <header className="h-20 px-8 flex items-center justify-between border-b border-gray-200 dark:border-white/10">
      <div>
        <h2 className="font-semibold text-lg">Surveillance Workspace</h2>
        <p className="text-xs text-gray-500">
          Violence Detection & Monitoring
        </p>
      </div>

      <div className="flex items-center gap-5">
        <button
          onClick={toggleTheme}
          className="p-2 rounded-lg hover:bg-gray-200 dark:hover:bg-white/10"
          title="Toggle theme"
        >
          {theme === 'dark' ? <Sun size={20} /> : <Moon size={20} />}
        </button>

        <button className="relative p-2">
          <Bell size={20} />
          <span className="absolute top-1 right-1 w-2 h-2 bg-red-500 rounded-full" />
        </button>

        <div className="w-9 h-9 rounded-full bg-blue-600 text-white flex items-center justify-center font-semibold">
          A
        </div>
      </div>
    </header>
  )
}
