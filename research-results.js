(() => {
  const $ = id => document.getElementById(id);
  const data = window.researchData;
  const labels = {
    round_robin:'Periodic round-robin',
    dispatch_only:'Dispatch priority only',
    dispatch_rank_risk:'Dispatch + MLP-2 score risk',
    dispatch_forecast:'Dispatch + path forecasts'
  };
  const budget = $('results-budget');
  const body = $('policy-table');
  const chart = $('outage-bars');
  function el(tag,text,className) {
    const element = document.createElement(tag);
    element.textContent = text;
    if(className) element.className = className;
    return element;
  }
  const pct = value => value.toFixed(2) + '%';

  function render() {
    const rows = data.ambulance.filter(row => row.probes === Number(budget.value));
    const reference = rows.find(row => row.policy === 'round_robin');
    const proposed = rows.find(row => row.policy === 'dispatch_forecast');
    $('kpi-outage').textContent = pct(proposed.priority_outage_pct);
    $('kpi-other').textContent = pct(proposed.other_outage_pct);
    $('kpi-delta').textContent = (reference.priority_outage_pct-proposed.priority_outage_pct).toFixed(2) + ' pp';
    body.replaceChildren(...rows.map(row => {
      const tr = document.createElement('tr');
      tr.append(...[labels[row.policy], row.probes.toLocaleString(), pct(row.priority_outage_pct),
        pct(row.other_outage_pct), row.priority_utility.toFixed(3), row.other_utility.toFixed(3)].map(value => el('td',value)));
      return tr;
    }));
    chart.replaceChildren(...[['High-priority ambulance','priority_outage_pct'],['Other ambulance','other_outage_pct']].map(([title,key]) => {
      const panel = el('div','','outage-panel');
      panel.append(el('h4',title));
      for (const row of rows) {
        const item = el('div','','outage-row');
        const track = el('div','','bar-track');
        track.setAttribute('aria-hidden','true');
        track.style.setProperty('--bar',row[key]+'%');
        track.append(document.createElement('i'));
        item.append(el('span',labels[row.policy]),el('strong',pct(row[key])),track);
        panel.append(item);
      }
      return panel;
    }));
  }

  budget.addEventListener('change', render);
  render();
  window.bindResearchCsv({
    key:'semantic-twin-research-csv',save:$('export-save'),current:$('export-download'),
    saved:$('export-saved'),status:$('export-status'),
    snapshot:() => {
      const dataset = $('export-data').value;
      return {name:'semantic-twin-'+dataset.replaceAll('_','-')+'.csv',rows:data[dataset]};
    }
  });
})();
