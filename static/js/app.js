const $ = id => document.getElementById(id), esc = v => String(v ?? '—').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
let data, photo, stream;
function show(id, b) {
    document.querySelectorAll('section,aside button').forEach(e => e.classList.remove('active'));
    $(id).classList.add('active');
    b.classList.add('active');
    if (id !== 'scanner' && stream) {
        stream.getTracks().forEach(t => t.stop());
        stream = null;
        $('cam').hidden = true;
    }
}
async function api(url, opt) {
    let r = await fetch(url, opt), d = await r.json();
    if (!r.ok)
        throw Error(d.error || 'Request failed');
    return d;
}
function msg(t, level = '') {
    const el = $('message');
    el.classList.remove('stock-low', 'stock-medium', 'stock-good', 'stock-unknown');
    if (level) el.classList.add('stock-' + level);
    el.textContent = t;
}
function stockAlert(s) {
    const a = s?.availability, n = s?.shortage;
    if (!s?.automatic || !Number.isFinite(a) || !Number.isFinite(n)) {
        msg('SCAN COMPLETE — Stock level could not be estimated. Verify shelf visually.', 'unknown');
        return;
    }
    const details = ` | Estimated availability: ${a}% | Estimated shortage: ${n} units`;
    if (n > 20 || a <= 50) msg('LOW STOCK — Replenish urgently' + details, 'low');
    else if (a < 80) msg('MEDIUM STOCK — Replenishment recommended' + details, 'medium');
    else msg('GOOD STOCK — No urgent replenishment required' + details, 'good');
    if (s.unresolved > 0) $('message').textContent += ' | Some gaps could not be estimated.';
}
const tile = (n, v) => `<div class="tile"><small>${n}</small><strong>${v}</strong></div>`;
async function refresh() {
    data = await api('/api/state');
    let p = data.products, known = p.filter(x => x.count !== null), sum = known.reduce((a, x) => a + x.count, 0), capacity = known.reduce((a, x) => a + x.capacity, 0);
    $('model').textContent = data.model ? 'Retail weights present' : 'Model setup required';
    $('kpis').innerHTML = tile('Visible units', known.length ? sum : '—') + tile('Observed availability', capacity ? Math.round(100 * sum / capacity) + '%' : '—') + tile('Low / empty', p.filter(x => ['Low', 'Empty'].includes(x.status)).length) + tile('Configured SKUs', p.length);
    $('bars').innerHTML = p.map(x => `<p>${esc(x.name)} · ${esc(x.count)} / ${x.capacity}</p><div class="bar"><i style="width:${Math.min(100, 100 * (x.count || 0) / x.capacity)}%"></i></div>`).join('') || 'Configure products to begin.';
    $('alerts').innerHTML = p.filter(x => x.gap > 0).map(x => `<p class="low">${esc(x.name)}: ${x.status}. Transfer up to ${x.refill} units; ${x.gap - x.refill} facing positions remain unfilled.</p>`).join('') || 'No confirmed shortage alerts.';
    $('table').innerHTML = '<table><tr><th>SKU</th><th>Visible</th><th>Capacity</th><th>Warehouse</th><th>Gap</th><th>Refill</th><th>Status</th><th></th></tr>' + p.map(x => `<tr><td>${esc(x.name)}</td><td>${esc(x.count)}</td><td>${x.capacity}</td><td>${x.warehouse}</td><td>${esc(x.gap)}</td><td>${esc(x.refill)}</td><td>${esc(x.status)}</td><td><button data-name="${esc(x.name)}" onclick="remove(this.dataset.name)">Delete</button></td></tr>`).join('') + '</table>';
    if(data.shelf?.automatic){renderReplenishment(data.shelf,'bars'); $('kpis').innerHTML=tile('Occupied facings',data.shelf.occupied_positions)+tile('Estimated capacity',data.shelf.total_positions)+tile('Estimated shortage',data.shelf.shortage)+tile('Availability',data.shelf.availability==null?'Unknown':data.shelf.availability+'%'); $('alerts').innerHTML=(data.shelf.replenishment||[]).filter(r=>r.shortage>0).map(r=>`<p class="low">${esc(r.name)}: estimated refill ${r.shortage}</p>`).join('')||'No gaps estimated; verify shelf visually.';}
    $('logs').innerHTML = data.scans.map(x => `<p>${esc(x.created)} UTC · ${x.total} visible units · ${esc(x.counts)}</p>`).join('') || 'No scans yet.';
}
async function remove(n) {
    if (confirm('Delete product?')) {
        await api('/api/products/' + encodeURIComponent(n), { method: 'DELETE' });
        refresh();
    }
}
$('product').onsubmit = async (e) => {
    e.preventDefault();
    try {
        await api('/api/products', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(Object.fromEntries(new FormData(e.target))) });
        refresh();
        msg('Product saved');
    }
    catch (e) {
        msg(e.message);
    }
};
async function scan() {
    try {
        let f = photo || $('media').files[0];
        if (!f)
            throw Error('Select media first');
        let d = new FormData();
        d.append('file', f, 'scan.' + (f.type === 'video/mp4' ? 'mp4' : 'jpg'));
        d.append('confidence', $('confidence').value);

        msg('Analyzing…');
        let r = await api('/api/scan', { method: 'POST', body: d });
        $('result').src = 'data:image/jpeg;base64,' + r.image;
        $('scanNote').textContent = r.note;
        $('counts').innerHTML = Object.entries(r.counts).map(([n,v])=>tile(esc(n),v)).join(''); renderReplenishment(r.shelf || {});
        photo = null;
        stockAlert(r.shelf);
        await refresh();
    }
    catch (e) {
        msg(e.message);
    }
}
async function camera() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({ video: true });
        $('cam').srcObject = stream;
        $('cam').hidden = false;
    }
    catch (e) {
        msg(e.message);
    }
}
function capture() {
    if (!stream)
        return;
    let c = document.createElement('canvas');
    c.width = $('cam').videoWidth;
    c.height = $('cam').videoHeight;
    c.getContext('2d').drawImage($('cam'), 0, 0);
    c.toBlob(b => {
        photo = b;
        scan();
    }, 'image/jpeg');
}
let forecastCharts = [];
let forecastData = [];
let chartLibrary;
function loadChartLibrary() {
    if (window.Chart) return Promise.resolve(window.Chart);
    if (!chartLibrary) chartLibrary = new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = 'https://cdn.jsdelivr.net/npm/chart.js@4.4.8/dist/chart.umd.min.js';
        script.onload = () => resolve(window.Chart);
        script.onerror = () => { chartLibrary = null; script.remove(); reject(new Error('Chart library unavailable. Check internet connection.')); };
        document.head.appendChild(script);
    });
    return chartLibrary;
}
const forecastColors = {'Coca-Cola':'#ef4444', 'Fanta':'#fb923c', 'Pepsi':'#60a5fa', 'Sprite':'#22c55e'};
function renderForecast(mode = 'area') {
    forecastCharts.forEach(c => c.destroy());
    forecastCharts = [];
    const host = $('predictions');
    const rows = forecastData.filter(x => x.future && x.future.length);
    if (!rows.length) { host.textContent = 'Insufficient sales history.'; return; }
    const fmt = n => Number(n).toLocaleString('en-IN');
    const sum = (x,n) => x.future.slice(0,n).reduce((a,b)=>a+Number(b.units),0);
    host.innerHTML = `<div class="fc-toolbar"><div><h2>30-day demand outlook</h2><p class="muted">Hover or tap a data point to explore predicted sales.</p></div><label>Chart type <select id="fcMode"><option value="area">Area</option><option value="line">Line</option><option value="bar">Bar</option></select></label></div>
    <div class="fc-summary"><div><small>Total 7-day demand</small><strong>${fmt(rows.reduce((a,x)=>a+sum(x,7),0))}</strong></div><div><small>Total 30-day demand</small><strong>${fmt(rows.reduce((a,x)=>a+sum(x,30),0))}</strong></div></div>
    <div class="fc-card"><h3>Brand comparison</h3><div class="fc-plot fc-wide"><canvas id="fcCombined" role="img" aria-label="Combined demand forecast"></canvas></div></div>
    <div class="fc-grid">${rows.map((x,i)=>`<article class="fc-card" style="--brand:${forecastColors[x.name]||'#94a3b8'}"><h3><span class="fc-dot"></span>${esc(x.name)}</h3><div class="fc-stats"><div><small>7-day demand</small><strong>${fmt(sum(x,7))}</strong></div><div><small>30-day demand</small><strong>${fmt(sum(x,30))}</strong></div><div><small>Peak daily units</small><strong>${fmt(Math.max(...x.future.map(y=>Number(y.units))))}</strong></div><div><small>Validation MAE</small><strong>${esc(x.mae)}</strong></div></div><div class="fc-plot"><canvas id="fcChart${i}" role="img" aria-label="${esc(x.name)} demand forecast"></canvas></div></article>`).join('')}</div>`;
    $('fcMode').value = mode;
    $('fcMode').onchange = e => renderForecast(e.target.value);
    const dates = [...new Set(rows.flatMap(x=>x.future.map(y=>y.day)))].sort();
    const make = (id, series, combined) => {
        const canvas = $(id);
        const datasets = series.map(x => {
            const color = forecastColors[x.name] || '#94a3b8';
            const values = new Map(x.future.map(y=>[y.day,Number(y.units)]));
            return {label:x.name,data:dates.map(d=>values.get(d)??null),borderColor:color,backgroundColor:mode==='bar'?color+'bb':color+'25',fill:mode==='area',borderWidth:2,tension:.3,pointRadius:mode==='bar'?0:2,pointHoverRadius:6,borderRadius:4};
        });
        forecastCharts.push(new Chart(canvas,{type:mode==='bar'?'bar':'line',data:{labels:dates,datasets},options:{responsive:true,maintainAspectRatio:false,animation:{duration:650},interaction:{mode:'index',intersect:false},plugins:{legend:{display:combined,labels:{color:'#cbd5e1',usePointStyle:true}},tooltip:{backgroundColor:'#08111e',titleColor:'#fff',bodyColor:'#e2e8f0',padding:12,callbacks:{title:items=>items[0].label,label:item=>`${item.dataset.label}: ${fmt(item.parsed.y)} predicted units`}}},scales:{x:{ticks:{color:'#94a3b8',maxTicksLimit:6,callback:function(v){return this.getLabelForValue(v).slice(5);}},grid:{display:false},title:{display:true,text:'Forecast date (MM-DD)',color:'#94a3b8'}},y:{beginAtZero:true,ticks:{color:'#94a3b8',precision:0},grid:{color:'#94a3b820'},title:{display:true,text:'Predicted units',color:'#94a3b8'}}}}}));
    };
    make('fcCombined',rows,true);
    rows.forEach((x,i)=>make('fcChart'+i,[x],false));
}
async function forecast() {
    try {
        msg('Preparing demand forecast…');
        let f = $('sales').files[0];
        if (f) {
            let d = new FormData(); d.append('file', f);
            await api('/api/sales', {method:'POST',body:d});
        }
        forecastData = await api('/api/forecast');
        await loadChartLibrary();
        renderForecast();
        msg('Demand forecast complete');
    } catch(e) { msg(e.message); }
}
function impact() {
    let n = id => Math.max(0, Number($(id).value));
    $('impact').innerHTML = tile('Monthly labour equivalent ₹', Math.round(Math.max(0, n('manual') - n('auto')) * 30 / 60 * n('wage'))) + tile('Potential recovered sales ₹', Math.round(n('salesvalue') * Math.min(100, n('loss')) * Math.min(100, n('recovery')) / 10000));
}
function renderReplenishment(s, target='replenishment') {
 const el=$(target); if(!el)return;
 if(!s.automatic){el.textContent='Run a new automatic shelf scan.';return;}
 const rows=s.replenishment||[];
 el.innerHTML='<div class="grid">'+tile('Estimated capacity',esc(s.total_positions))+tile('Occupied facings',esc(s.occupied_positions))+tile('Estimated shortage',esc(s.shortage))+tile('Availability',s.availability==null?'Unknown':s.availability+'%')+'</div><h3>Automatic replenishment list</h3><div class="scroll"><table><tr><th>Likely brand</th><th>Visible</th><th>Estimated capacity</th><th>Refill estimate</th></tr>'+rows.map(r=>`<tr><td>${esc(r.name)}</td><td>${r.visible}</td><td>${r.capacity}</td><td>${r.shortage}</td></tr>`).join('')+'</table></div><p class="muted">Visible area only. Unknown means brand cannot be inferred. Missed detections may look like gaps. Unresolved gap regions: '+esc(s.unresolved)+'. Zero estimated shortage does not prove full stock.</p>';
}
refresh().catch(e=>msg(e.message));
impact();
