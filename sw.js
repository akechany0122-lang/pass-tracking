// SUBSTANTIALLY — 展示用の Service Worker
// 外部の素材（MediaPipe のモデル・WASM、OpenCV.js、lil-gui、フォント）は一度読み込んだら手元に保存し、
// 次からはそれを使う（ネットが切れても、ページの読み込み直しで止まらない）。
// このサイト自身のファイルは、まずネットから取り（更新を反映）、取れなければ保存したものを使う。
const CACHE = 'substantially-v1';
const EXTERNAL = /(^|\.)(cdn\.jsdelivr\.net|storage\.googleapis\.com|fonts\.googleapis\.com|fonts\.gstatic\.com)$/;

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));

self.addEventListener('fetch', (e) => {
    const req = e.request;
    if (req.method !== 'GET' || req.headers.has('range')) return;
    const url = new URL(req.url);
    if (EXTERNAL.test(url.hostname)) {
        e.respondWith((async () => {
            const cache = await caches.open(CACHE);
            const hit = await cache.match(req);
            if (hit) return hit;
            const res = await fetch(req);
            if (res.ok || res.type === 'opaque') cache.put(req, res.clone()).catch(() => { });
            return res;
        })());
        return;
    }
    if (url.origin === self.location.origin) {
        e.respondWith((async () => {
            try {
                const res = await fetch(req);
                if (res.ok) {
                    const copy = res.clone();
                    caches.open(CACHE).then(c => c.put(req, copy)).catch(() => { });
                }
                return res;
            } catch (err) {
                const hit = await caches.match(req, { ignoreSearch: req.mode === 'navigate' });
                if (hit) return hit;
                throw err;
            }
        })());
    }
});
