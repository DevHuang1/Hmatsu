/* Hmatsu service worker: caches the app shell so the UI still opens when the
 * network is down. API calls and audio uploads are never cached. Bump
 * VERSION when the shell changes; old caches are deleted on activate. */
const VERSION = "hmatsu-shell-v3";
const SHELL_CACHE = VERSION;

const SHELL_URLS = [
  "/",
  "/index.html",
  "/manifest.webmanifest",
  "/icon.svg",
  "/recorder-worklet.js",
];

const STATIC_PATHS = new Set([
  "/", "/index.html", "/manifest.webmanifest", "/icon.svg", "/recorder-worklet.js",
]);

function isNetworkOnly(pathname) {
  return pathname === "/api" || pathname.startsWith("/api/") ||
    pathname === "/transcribe" || pathname === "/structure" || pathname === "/health";
}

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(SHELL_CACHE);
    // allSettled: the AudioWorklet may not be deployed yet, and one missing
    // optional file must not fail the whole install.
    await Promise.allSettled(SHELL_URLS.map(async (url) => {
      const resp = await fetch(url, { cache: "no-cache" });
      if (resp.ok) await cache.put(url, resp);
    }));
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter((key) => key !== SHELL_CACHE)
      .map((key) => caches.delete(key)));
    await self.clients.claim();
  })());
});

async function networkFirst(request) {
  try {
    const resp = await fetch(request);
    const url = new URL(request.url);
    if (resp.ok && (url.pathname === "/" || url.pathname === "/index.html")) {
      const cache = await caches.open(SHELL_CACHE);
      await cache.put("/index.html", resp.clone());
    }
    return resp;
  } catch (err) {
    const cached = await caches.match("/index.html");
    if (cached) return cached;
    throw err;
  }
}

async function staleWhileRevalidate(request) {
  const cache = await caches.open(SHELL_CACHE);
  const cached = await cache.match(request, { ignoreSearch: true });
  const network = fetch(request).then(async (resp) => {
    if (resp.ok) {
      try {
        await cache.put(request, resp.clone());
      } catch (err) {
        /* quota exceeded: keep serving without caching */
      }
    }
    return resp;
  }).catch(() => undefined);
  if (cached) {
    // Refresh in the background; answer immediately from the cache.
    network.catch(() => undefined);
    return cached;
  }
  const fresh = await network;
  return fresh || Response.error();
}

// Background Sync outbox: index.html registers the "athan-upload-queue" tag
// whenever chunks or an upload are waiting. The browser fires this event when
// connectivity returns; we wake every open client so it can drain its queue
// (the queued audio lives in IndexedDB in the page, not here). With no client
// open the event still resolves cleanly, so the browser does not keep retrying.
self.addEventListener("sync", (event) => {
  if (event.tag !== "athan-upload-queue") return;
  event.waitUntil((async () => {
    const clients = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
    for (const client of clients) {
      try {
        client.postMessage({ type: "athan-sync" });
      } catch (err) {
        /* a client can disappear mid-loop; keep waking the others */
      }
    }
  })().catch(() => undefined));
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET") return;  // uploads and API writes bypass
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (isNetworkOnly(url.pathname)) return;
  if (request.mode === "navigate") {
    event.respondWith(networkFirst(request));
  } else if (STATIC_PATHS.has(url.pathname)) {
    event.respondWith(staleWhileRevalidate(request));
  }
});
