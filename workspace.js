if (location.origin === 'http://localhost:8881') location.replace('http://127.0.0.1:8881' + location.pathname + location.search + location.hash);
const managedTwin = location.origin === 'http://127.0.0.1:8881';
const publicDemo = location.hostname.endsWith('.github.io');
async function startTwinService(name) {
  if (!managedTwin) return;
  for (let attempt=0; attempt<4; attempt++) {
    const response = await fetch('/workspace/start/' + name, {method:'POST'});
    if (response.ok) return;
    const reason = await response.text();
    if (name !== 'training' || !reason.includes('taking longer to start') || attempt === 3)
      throw new Error(reason);
  }
}

if (document.querySelector("#studio-startup")) (() => {
  const notice = document.querySelector('#studio-startup');
  const message = notice.querySelector('span');
  const retry = document.querySelector('#studio-retry');
  const panels = ['.model-tabs', '#mlp1-panel', '#mlp2-panel'].map(selector => document.querySelector(selector));
  if (publicDemo) {
    panels.forEach(panel => { panel.hidden = true; });
    message.textContent = 'Model training and inference run in the local Python workspace.';
    const setup = notice.querySelector('a');
    setup.href = 'https://github.com/A2B-Space/SemanticTwin#open-the-integrated-workspace';
    setup.textContent = 'Local setup instructions';
    setup.hidden = false;
    return;
  }
  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = src;
      script.onload = resolve;
      script.onerror = () => reject(new Error('Could not load ' + src));
      document.body.appendChild(script);
    });
  }
  async function start() {
    panels.forEach(panel => { panel.inert = true; });
    retry.hidden = true;
    message.textContent = 'Connecting to the training service…';
    try {
      await startTwinService('training');
      const status = await fetch('http://127.0.0.1:8797/api/mlp1/checkpoints', {cache:'no-store'});
      if (!status.ok) throw new Error('Training service returned ' + status.status);
    } catch (error) {
      message.textContent = managedTwin ? 'Training service could not start. ' + error.message :
        'Open Digital Twin.cmd in the 3D folder, then open the local Model Studio.';
      notice.querySelector('a').hidden = managedTwin;
      retry.hidden = false;
      return;
    }
    try {
      await loadScript('training.js');
      await loadScript('mlp2-dashboard.js');
      panels.forEach(panel => { panel.inert = false; });
      notice.hidden = true;
    } catch (error) {
      message.textContent = error.message + '. Reload the page to retry.';
    }
  }
  retry.onclick = start;
  start();
})();

async function showSavedCaptures(){
  const label=document.querySelector('#saved-captures');
  if(!label || !managedTwin)return;
  try{
    await startTwinService('training');
    const response=await fetch('http://127.0.0.1:8797/api/datasets');
    if(!response.ok)throw Error('Dataset catalog unavailable');
    const runs=await response.json();
    label.textContent=runs.length+' saved runs available in Model Studio · '+runs.reduce((n,r)=>n+r.frames,0)+' frames';
  }catch(error){label.textContent=error.message;}
}
window.addEventListener('capture-saved',showSavedCaptures);
showSavedCaptures();
