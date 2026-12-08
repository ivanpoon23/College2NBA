// Helpers shared by both scrapers. Paste into the browser console on the target site
// (basketball-reference.com or sports-reference.com) before the scraper file.
// Why the browser: Sports Reference blocks most non-browser clients, so collection runs
// as same-origin fetch() calls from a page on the site itself.
// Politeness: one request at a time, 3.5 s between requests (site limit is 20/min),
// back off 60 s on HTTP 429. Results are cached in memory/localStorage so a page
// is never fetched twice; the run can resume after a reload.
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function get(url, log) {
  for (let i = 0; i < 3; i++) {
    const r = await fetch(url);
    if (r.status === 429) { log.push('429 ' + url); await sleep(60000); continue; }
    if (!r.ok) throw new Error(r.status + ' ' + url);
    return r.text();
  }
  throw new Error('429x3 ' + url);
}
// Sports Reference hides many tables inside HTML comments; strip the comment markers.
const parse = h => new DOMParser().parseFromString(h.replace(/<!--|-->/g, ''), 'text/html');
// Download an object as a JSON file (lands in ~/Downloads; then moved to data/raw/).
function download(obj, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(obj)], { type: 'application/json' }));
  a.download = name; document.body.appendChild(a); a.click();
}
