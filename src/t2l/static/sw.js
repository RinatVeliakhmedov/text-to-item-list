// Receives what Android shares to the installed app. Nothing is cached for offline use.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (e) => {
  if (e.request.method === "POST" && new URL(e.request.url).pathname === "/share") e.respondWith(receive(e.request));
});

// Keep the shared items for the page, which picks them up and deletes them (receiveShared in index.html).
// Each share gets its own cache, so that two in a row don't mix.
async function receive(request) {
  try {
    const form = await request.formData();
    const id = `${Date.now()}-${Math.random().toString(36).slice(2)}`;
    const cache = await caches.open(`shared-${id}`);
    let n = 0;
    for (const f of form.getAll("files")) {
      if (!(f instanceof File) || !f.size) continue;
      await cache.put(`/shared/${n++}`, new Response(f, {
        headers: { "Content-Type": f.type || "application/octet-stream", "X-Name": encodeURIComponent(f.name || "shared") } }));
    }
    const given = (k) => { const v = form.get(k); return typeof v === "string" && v.trim() ? [v] : []; };
    let body = [...given("text"), ...given("url")];
    if (!body.length && !n) body = given("title");   // titles only name the shared thing
    if (body.length) await cache.put("/shared/text", new Response(body.join("\n")));
    return Response.redirect(`/?shared=${id}`, 303);
  } catch {
    return Response.redirect("/?share-failed=1", 303);
  }
}
