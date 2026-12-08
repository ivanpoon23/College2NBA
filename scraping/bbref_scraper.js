// Run on https://www.basketball-reference.com (after common.js).
// 1) Draft pages /draft/NBA_{2010..2023}.html -> pick, team, player link, college.
// 2) For each drafted player with a college: the player page -> birth date,
//    height/weight, position, link to his Sports Reference college page, and the
//    per-game table (season, age, team, league, games, minutes) used for the label.
// Output: download(B.draft,'bbref_draft.json'); download(B.players,'bbref_players.json')
window.__bb = JSON.parse(localStorage.getItem('__bb') || 'null') || { draft: {}, players: {}, errors: [], log: [] };
const B = window.__bb;
const save = () => localStorage.setItem('__bb', JSON.stringify(B));
window.__run = (async () => {
  for (let y = 2010; y <= 2023; y++) {
    if (B.draft[y]) continue;
    const d = parse(await get('/draft/NBA_' + y + '.html', B.log));
    B.draft[y] = [...d.querySelectorAll('#stats tbody tr')].map(r => {
      const g = s => r.querySelector('[data-stat=' + s + ']');
      const pa = g('player')?.querySelector('a');
      return { pick: +g('pick_overall')?.textContent, team: g('team_id')?.textContent, player: g('player')?.textContent,
               bbref: pa ? pa.getAttribute('href') : null, college: g('college_name')?.textContent || '', nba_g: g('g')?.textContent || '' };
    }).filter(r => Number.isInteger(r.pick));
    save(); await sleep(3500);
  }
  const todo = Object.entries(B.draft).flatMap(([y, rs]) => rs.map(r => ({ ...r, year: +y })))
    .filter(r => r.college && r.bbref && !B.players[r.bbref]);
  for (const r of todo) {
    try {
      const h = await get(r.bbref, B.log); const d = parse(h);
      const meta = (d.querySelector('#meta')?.innerText || '').replace(/\s+/g, ' ');
      const cbb = [...new Set([...h.matchAll(/sports-reference\.com\/cbb\/players\/[a-z0-9-]+\.html/g)].map(x => x[0]))];
      const t = d.querySelector('#per_game_stats');
      const seasons = t ? [...t.querySelectorAll('tbody tr')].map(x => {
        const g = s => x.querySelector('[data-stat=' + s + ']')?.textContent;
        return [g('year_id'), g('age'), g('team_name_abbr'), g('comp_name_abbr'), g('games'), g('mp_per_g')];
      }) : [];
      B.players[r.bbref] = { birth: (h.match(/data-birth="([^"]+)"/) || [])[1] || null,
        ht: (meta.match(/(\d-\d+), (\d+)lb/) || []).slice(1), pos: (meta.match(/Position: (.*?) ▪/) || [])[1] || null, cbb, seasons };
    } catch (e) { B.errors.push(String(e)); }
    save(); await sleep(3500);
  }
  B.done = true; save();
})();
