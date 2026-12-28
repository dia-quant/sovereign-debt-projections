// Writes dashboard/map.json: a grid of dots on an Equal Earth map, grouped by country. Only needed if the map itself changes.
// npm install d3-geo@3 topojson-client@3 world-atlas@2 world-countries@5, then: NODE_PATH=<node_modules> node scripts/map.cjs
const fs = require('fs'), path = require('path'), topo = require('topojson-client'), world = require('world-atlas/countries-50m.json'), info = require('world-countries');
(async () => {
  const d3 = await import(require.resolve('d3-geo'));
  const W = 1200, STEP = 8, ROT = [-12, 0], proj = d3.geoEqualEarth().rotate(ROT).fitWidth(W, { type: 'Sphere' });
  const iso = Object.fromEntries(info.map(c => [c.ccn3, c.cca3])), FIX = { Kosovo: 'XKX' };
  const land = topo.feature(world, world.objects.countries).features.filter(f => f.properties.name !== 'Antarctica')
    .map(f => ({ f, id: iso[f.id] || FIX[f.properties.name] || 'OTH', b: d3.geoBounds(f) }));
  const top = proj([12, 78])[1], bottom = proj([12, -56])[1], dots = {}, taken = new Set();
  for (let r = 0; top + r * STEP < bottom; r++) for (let c = 0; c * STEP < W; c++) {
    const p = proj.invert([c * STEP + STEP / 2, top + r * STEP]); if (!p || Math.abs(p[0]) > 180) continue;
    const back = proj(p); if (Math.abs(back[0] - c * STEP - STEP / 2) > 1) continue;
    const hit = land.find(({ f, b }) => p[1] >= b[0][1] && p[1] <= b[1][1] && d3.geoContains(f, p));
    if (hit) { (dots[hit.id] ??= []).push(c, r); taken.add(c + ',' + r); }
  }
  const keep = new Set(fs.readFileSync(path.join(__dirname, '../data/crisis_panel.csv'), 'utf8').split('\n').map(l => l.split(',')[0]));
  const at = {};                                        // countries too small to catch a grid point get one dot at their real position, if the crisis model covers them
  for (const c of info) { const p = proj([c.latlng[1], c.latlng[0]]), x = +(p[0] / STEP - .5).toFixed(1), y = +((p[1] - top) / STEP).toFixed(1); at[c.cca3] = [x, y]; if (!dots[c.cca3] && keep.has(c.cca3)) dots[c.cca3] = [x, y]; }
  const g = d3.geoGraticule().step([30, 30]).extent([[-180, -80], [180, 80.1]])(), pg = d3.geoPath(proj);
  const svg = pg(g).replace(/-?\d+\.\d+/g, v => (+v).toFixed(0)), edge = pg({ type: 'Sphere' }).replace(/-?\d+\.\d+/g, v => (+v).toFixed(0));
  fs.writeFileSync(path.join(__dirname, '../dashboard/map.json'), JSON.stringify({ step: STEP, width: W, top: Math.round(top), height: Math.round(bottom - top), lines: svg, edge, dots, at }));
  console.log(Object.keys(dots).length, 'countries', Object.values(dots).reduce((a, d) => a + d.length / 2, 0), 'dots', Math.round(bottom - top), 'high', fs.statSync(path.join(__dirname, '../dashboard/map.json')).size);
})();
