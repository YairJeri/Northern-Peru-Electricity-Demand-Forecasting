import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'astro/config';
import preact from '@astrojs/preact';

const relativeAssetsIntegration = () => ({
  name: 'relative-assets',
  hooks: {
    'astro:build:done': ({ dir }) => {
      const outDir = fileURLToPath(dir);
      const indexPath = path.join(outDir, 'index.html');
      if (fs.existsSync(indexPath)) {
        const html = fs.readFileSync(indexPath, 'utf-8');
        fs.writeFileSync(indexPath, html.replaceAll('"/assets/', '"./assets/'), 'utf-8');
      }
    },
  },
});

export default defineConfig({
  integrations: [preact(), relativeAssetsIntegration()],
  output: 'static',
  outDir: '../docs',
  build: {
    assets: 'assets',
  },
});
