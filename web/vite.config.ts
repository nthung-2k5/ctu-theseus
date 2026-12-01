import path from 'node:path'
import babel from '@rolldown/plugin-babel'
import tailwindcss from '@tailwindcss/vite'
import react, { reactCompilerPreset } from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Only the end-to-end test sets this: it serves the production build with `vite preview` and needs /api to reach the
// API. In development the Aspire proxy does that, and in production Caddy does. The Host header is kept, because the
// API compares it with the browser's Origin.
const apiProxy = process.env.OMNITRAIN_API_PROXY

// https://vite.dev/config/
export default defineConfig({
  preview: apiProxy ? { proxy: { '/api': { target: apiProxy, changeOrigin: false } } } : {},
  plugins: [react(), babel({ presets: [reactCompilerPreset()] }), tailwindcss()],
  resolve: {
    alias: {
      '@schema': path.resolve(import.meta.dirname, '../schema'),
      '@public': path.resolve(import.meta.dirname, '.'),
    },
  },
  server: {
    allowedHosts: ['aspire.dev.internal'],
  },
})
