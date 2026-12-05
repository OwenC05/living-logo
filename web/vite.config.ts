import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

export default defineConfig({
  plugins: [react()],
  // Two pages: the demo (index.html) and the WebGL parity check (parity.html).
  input: {
    demo: 'index.html',
    parity: 'parity.html',
  },
  test: {
    include: ['test/**/*.test.ts'],
    environment: 'node',
  },
})
