// Browser-only build of the renderer: every window.alice capability is the mock in src/renderer/src/bridge/mock.ts.
// `npm run dev:web` serves it on http://127.0.0.1:18973 for UI work without Electron; `npm run build:web` writes
// out/web (used by the screenshot tests).
import { resolve } from 'node:path';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  root: resolve(__dirname, 'src/renderer'),
  publicDir: resolve(__dirname, 'src/renderer/public'),
  base: './',
  resolve: { alias: { '@': resolve(__dirname, 'src/renderer/src'), '@shared': resolve(__dirname, 'src/shared') } },
  plugins: [react(), tailwindcss()],
  define: { 'import.meta.env.ALICE_WEB_MOCK': JSON.stringify(true) },
  server: { port: 18973, strictPort: false, host: '127.0.0.1' },
  build: {
    outDir: resolve(__dirname, 'out/web'),
    emptyOutDir: true,
    rollupOptions: {
      input: {
        index: resolve(__dirname, 'src/renderer/index.html'),
        settings: resolve(__dirname, 'src/renderer/settings.html'),
        pet: resolve(__dirname, 'src/renderer/pet.html'),
        confirm: resolve(__dirname, 'src/renderer/confirm.html'),
      },
    },
  },
});
