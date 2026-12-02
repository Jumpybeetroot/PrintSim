/* PrintSim GitHub Pages Service Worker
 *
 * Caching strategy:
 *   - Cache-first: immutable hardware superelements (`pages-data/assets/.../*.npz`),
 *     PBR hardware meshes (`api/assets/hardware/.../*.glb`), and pinned Pyodide CDN
 *     runtime/wheels (`cdn.jsdelivr.net/pyodide/v0.27.5/...`).
 *   - Network-first: `manifest.json` and HTML documents so new deployments take effect
 *     immediately when online while still degrading gracefully offline.
 */

const IMMUTABLE_CACHE = "printsim-sw-immutable-v1";
const RUNTIME_CACHE = "printsim-sw-runtime-v1";
const ACTIVE_CACHES = new Set([IMMUTABLE_CACHE, RUNTIME_CACHE]);

self.addEventListener("install", (event) => {
  event.waitUntil(self.skipWaiting());
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((names) =>
        Promise.all(
          names
            .filter((name) => name.startsWith("printsim-sw-") && !ACTIVE_CACHES.has(name))
            .map((name) => caches.delete(name))
        )
      )
      .then(() => self.clients.claim())
  );
});

function isImmutableAsset(url) {
  if (url.hostname === "cdn.jsdelivr.net" && url.pathname.startsWith("/pyodide/v0.27.5/")) {
    return true;
  }
  if (url.origin === self.location.origin) {
    if (url.pathname.includes("/pages-data/assets/") && url.pathname.endsWith(".npz")) {
      return true;
    }
    if (url.pathname.includes("/api/assets/hardware/") && url.pathname.endsWith(".glb")) {
      return true;
    }
  }
  return false;
}

function isNetworkFirstDocument(request, url) {
  if (request.mode === "navigate") return true;
  if (url.origin !== self.location.origin) return false;
  if (url.pathname.endsWith("/pages-data/manifest.json")) return true;
  if (url.pathname.endsWith(".html") || url.pathname.endsWith("/")) return true;
  return false;
}

async function cacheFirst(request, cacheName) {
  const cache = await caches.open(cacheName);
  const cached = await cache.match(request);
  if (cached) return cached;
  const response = await fetch(request);
  if (response && (response.ok || response.type === "opaque")) {
    try {
      await cache.put(request, response.clone());
    } catch {
      // ignore quota errors
    }
  }
  return response;
}

async function networkFirst(request, cacheName) {
  const cache = await caches.open(cacheName);
  try {
    const response = await fetch(request);
    if (response && response.ok) {
      try {
        await cache.put(request, response.clone());
      } catch {
        // ignore quota errors
      }
    }
    return response;
  } catch (err) {
    const cached = await cache.match(request);
    if (cached) return cached;
    throw err;
  }
}

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;
  let url;
  try {
    url = new URL(request.url);
  } catch {
    return;
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") return;

  if (isImmutableAsset(url)) {
    event.respondWith(cacheFirst(request, IMMUTABLE_CACHE));
    return;
  }

  if (isNetworkFirstDocument(request, url)) {
    event.respondWith(networkFirst(request, RUNTIME_CACHE));
  }
});
