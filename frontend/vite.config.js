import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// the Python API: python3 -m uvicorn backend.app:app --port 8765
const proxy = { '/api': 'http://127.0.0.1:8765' }

export default defineConfig({
  plugins: [react()],
  // '..' lets the app read ../data/pima-indians-diabetes.csv, the one copy of the dataset
  server: { port: 5180, strictPort: true, fs: { allow: ['..'] }, proxy },
  preview: { port: 5180, strictPort: true, proxy },
})
