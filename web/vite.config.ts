import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const backend = process.env.S2S_BACKEND ?? 'http://localhost:8765'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': backend,
      '/ws': { target: backend.replace(/^http/, 'ws'), ws: true },
    },
  },
})
