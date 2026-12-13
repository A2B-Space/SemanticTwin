(() => {
  function serialize(rows) {
    if (!rows.length) return '';
    const keys = Object.keys(rows[0]);
    const cell = value => '"' + String(value ?? '').replaceAll('"', '""') + '"';
    return [keys.map(cell).join(','), ...rows.map(row => keys.map(key => cell(row[key])).join(','))].join('\r\n') + '\r\n';
  }

  function download(record) {
    const url = URL.createObjectURL(new Blob([record.csv], {type:'text/csv;charset=utf-8'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = record.name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  window.bindResearchCsv = ({key, save, current, saved, status, snapshot}) => {
    function restore() {
      try {
        const record = JSON.parse(localStorage.getItem(key) || 'null');
        return record && typeof record.csv === 'string' && typeof record.name === 'string' ? record : null;
      } catch {
        return null;
      }
    }
    function update() {
      const record = restore();
      saved.disabled = !record;
      if (record) status.textContent = 'Saved in this browser: ' + record.name;
    }
    function record() {
      const {name, rows} = snapshot();
      return {name, csv: serialize(rows)};
    }
    save.onclick = () => {
      try {
        localStorage.setItem(key, JSON.stringify(record()));
        update();
      } catch {
        status.textContent = 'Browser storage is unavailable. Use Download CSV to keep a copy.';
      }
    };
    current.onclick = () => download(record());
    saved.onclick = () => {
      const value = restore();
      if (value) download(value);
    };
    update();
  };
})();
