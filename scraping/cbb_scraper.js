// Run on https://www.sports-reference.com (after common.js).
// 1) School ratings pages /cbb/seasons/men/{2006..2023}-ratings.html -> SOS, SRS, W-L per school.
// 2) Each college player page listed in bbref_players.json (C.queue) -> bio line (incl. RSCI
//    recruiting rank and the "Draft:" line used to verify the match) and the per-game,
//    totals, per-40-minutes, per-100-possessions and advanced tables, every season.
// Output: download(C.ratings,'cbb_ratings.json'); download(C.players,'cbb_players.json')
window.__cb = JSON.parse(localStorage.getItem('__cb') || 'null') || { ratings: {}, players: {}, queue: [], errors: [], log: [] };
const C = window.__cb;
const save = () => { try { localStorage.setItem('__cb', JSON.stringify(C)); } catch (e) { /* over quota: keep in memory */ } };
const cells = tr => { const o = {}; tr.querySelectorAll('th,td').forEach(c => { const s = c.dataset.stat; if (!s || s === 'x' || s === 'y') return;
  o[s] = c.textContent; const a = c.querySelector('a');
  if (a && ['team_name_abbr', 'school_name', 'conf_abbr'].includes(s)) o[s + '_href'] = a.getAttribute('href'); }); return o; };
// Fill the queue from bbref_players.json, e.g. C.queue.push('/cbb/players/john-wall-1.html')
window.__cbrun = (async () => {
  for (let y = 2006; y <= 2023; y++) {
    if (C.ratings[y]) continue;
    const d = parse(await get('/cbb/seasons/men/' + y + '-ratings.html', C.log));
    C.ratings[y] = [...d.querySelectorAll('#ratings tbody tr')].filter(r => r.querySelector('[data-stat=school_name]')).map(cells);
    save(); await sleep(3500);
  }
  while (true) {
    const u = C.queue.find(u => !C.players[u]);
    if (!u) { if (C.queueClosed) break; await sleep(5000); continue; }
    try {
      const d = parse(await get(u, C.log));
      const meta = (d.querySelector('#meta')?.innerText || '').replace(/\s+/g, ' ').split('More player info')[0];
      const tabs = {};
      for (const id of ['players_per_game', 'players_totals', 'players_per_min', 'players_per_poss', 'players_advanced']) {
        const t = d.getElementById(id); tabs[id] = t ? [...t.querySelectorAll('tbody tr, tfoot tr')].map(cells) : null;
      }
      C.players[u] = { meta, tabs };
    } catch (e) { C.errors.push(String(e)); C.players[u] = { error: String(e) }; }
    save(); await sleep(3500);
  }
  C.done = true; save();
})();
