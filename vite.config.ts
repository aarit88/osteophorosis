import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes('node_modules')) return undefined;
          if (id.includes('/react/') || id.includes('/react-dom/') || id.includes('/scheduler/')) return 'vendor-react';
          if (id.includes('jspdf') || id.includes('fflate')) return 'vendor-pdf';
          if (id.includes('canvg') || id.includes('qrcode') || id.includes('svg-pathdata') || id.includes('stackblur-canvas')) return 'vendor-svg';
          if (id.includes('html2canvas')) return 'vendor-canvas';
          if (id.includes('recharts')) return 'vendor-recharts';
          if (id.includes('d3-') || id.includes('victory-vendor')) return 'vendor-d3';
          if (id.includes('framer-motion')) return 'vendor-motion';
          if (id.includes('i18next')) return 'vendor-i18n';
          if (id.includes('lucide-react')) return 'vendor-icons';
          return undefined;
        },
      },
    },
  },
  server: {
    host: '0.0.0.0',
    port: 3000,
    allowedHosts: true,
  },
  preview: {
    host: '0.0.0.0',
    port: 3000,
    allowedHosts: true,
  },
});
