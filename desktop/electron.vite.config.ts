import { resolve } from 'node:path';
import { defineConfig } from 'electron-vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const shared = resolve(__dirname, 'src/shared');

export default defineConfig({
  main: {
    resolve: { alias: { '@shared': shared } },
    build: {
      externalizeDeps: true,
      rollupOptions: { input: { index: resolve(__dirname, 'src/main/index.ts') } },
    },
  },
  preload: {
    resolve: { alias: { '@shared': shared } },
    build: {
      // sandboxed preloads must be a single CommonJS file (no require() of node modules)
      externalizeDeps: false,
      rollupOptions: {
        input: { index: resolve(__dirname, 'src/preload/index.ts') },
        output: { format: 'cjs', entryFileNames: '[name].cjs' },
      },
    },
  },
  renderer: {
    root: resolve(__dirname, 'src/renderer'),
    publicDir: resolve(__dirname, 'src/renderer/public'),
    base: './',
    resolve: { alias: { '@': resolve(__dirname, 'src/renderer/src'), '@shared': shared } },
    plugins: [react(), tailwindcss()],
    server: { port: 18972, strictPort: false, host: '127.0.0.1' },
    build: {
      minify: true,
      rollupOptions: {
        input: {
          settings: resolve(__dirname, 'src/renderer/settings.html'),
          pet: resolve(__dirname, 'src/renderer/pet.html'),
          confirm: resolve(__dirname, 'src/renderer/confirm.html'),
        },
      },
    },
  },
});
