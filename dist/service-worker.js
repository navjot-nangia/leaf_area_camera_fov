const CACHE_NAME = "leaf-area-v3-scan";
const APP_SHELL = [
  "./", "./index.html", "./styles.css", "./fonts/Inter-Regular.woff", "./fonts/Inter-Bold.woff",
  "./app.js", "./measurement.js", "./history.js", "./manifest.webmanifest",
  "./icons/icon-192.png", "./icons/icon-512.png", "./icons/icon-maskable-512.png", "./icons/apple-touch-icon.png"
];
const ASSET_URLS = new Set(APP_SHELL.map(path=>new URL(path,self.registration.scope).href));

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE_NAME).then(cache => cache.addAll(APP_SHELL)));
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  // GitHub Pages projects can share an origin. Do not delete other apps' offline data.
  event.waitUntil(caches.keys()
    .then(keys=>Promise.all(keys.filter(key=>key.startsWith("leaf-area-")&&key!==CACHE_NAME).map(key=>caches.delete(key))))
    .then(()=>self.clients.claim()));
});

self.addEventListener("fetch", (event) => {
  if(event.request.method!=="GET" || !event.request.url.startsWith(self.registration.scope)) return;
  const target=new URL(event.request.url);
  target.search="";
  const navigation=event.request.mode==="navigate";
  if(!navigation&&!ASSET_URLS.has(target.href))return;
  // Refresh the app shell online; keep it available for offline field work.
  event.respondWith((async()=>{
    const cache=await caches.open(CACHE_NAME);
    try {
      const response=await fetch(event.request);
      if(response.ok) { await cache.put(navigation?new URL("./",self.registration.scope).href:target.href,response.clone()); return response; }
      return await cache.match(navigation?"./":target.href)||response;
    } catch {
      return await cache.match(navigation?"./":target.href)||Response.error();
    }
  })());
});
