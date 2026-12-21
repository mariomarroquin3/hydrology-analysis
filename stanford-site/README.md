# stanford-site

A thin wrapper that builds the course submission in [`../stanford`](../stanford) as a normal website.
The submission itself cannot contain a build setup, so `index.html`, `main.jsx` and `vite.config.js` live here.

```bash
npm install
npm run dev     # http://localhost:5173
npm run build   # static site in dist/
```

GitHub Pages publishes this build at the site root and the satellite-map app in [`../app`](../app) under `/mapa/`
(see `.github/workflows/pages.yml`).
