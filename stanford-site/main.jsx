// Wraps the Stanford submission (../stanford/App.jsx) so it can also be built as a normal website.
import { createRoot } from 'react-dom/client'
import App from '../stanford/App.jsx'

createRoot(document.getElementById('root')).render(<App />)
