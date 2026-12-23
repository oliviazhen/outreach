// Extract the chart data behind the Shift SME Economy Index pages.
//
// The charts on shift.com.au embed their data as arrays in inline scripts.


(() => {
  const out = {};
  for (const s of document.scripts) {
    if (s.src) continue;
    const t = s.textContent;
    const fig = t.match(/data-figure=\\?"([\w-]+)\\?"/);
    if (!fig || !/data:\s*\[/.test(t)) continue;
    const columns = (t.match(/\/\/ Columns: ([^\n]+)/) || [])[1];
    const block = t.slice(t.indexOf('data: [') + 7);
    const rows = [...block.slice(0, block.indexOf('\n    ]')).matchAll(/\[([^\[\]]+)\]/g)]
      .map((m) => m[1].split(',').map((v) => v.trim().replace(/"/g, '')).join(','));
    out[fig[1]] = (columns ? columns + '\n' : '') + rows.join('\n');
  }
  for (const [figure, csv] of Object.entries(out)) console.log(`--- figure ${figure} ---\n${csv}`);
  return Object.keys(out);
})();
