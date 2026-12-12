import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  base: './',
  plugins: [react()],
  // the app lives one folder up, so its imports must resolve to this project's packages
  resolve: { dedupe: ['react', 'react-dom', 'recharts', 'katex'] },
  server: { fs: { allow: ['..'] } },
})
