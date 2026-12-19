import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  // '..' lets the app read ../data/pima-indians-diabetes.csv, the one copy of the dataset
  server: { port: 5180, strictPort: true, fs: { allow: ['..'] } },
  preview: { port: 5180, strictPort: true },
})
