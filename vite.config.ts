import { readFileSync } from 'node:fs';
import { DELIVERABLE_CATALOG } from './catalog';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig(({ mode }) => ({
  plugins: [react(), tailwindcss(), mode === 'demo' && {
    name: 'publish-python-kit',
    generateBundle() {
      const files = DELIVERABLE_CATALOG.map(file => ({
        ...file,
        content: readFileSync(file.path, 'utf8'),
      }));
      this.emitFile({ type: 'asset', fileName: 'kit.json', source: JSON.stringify({ files }) });
    },
  }],
  server: {
    hmr: false,
    ws: false,
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
}));
