(() => {
  const API='http://127.0.0.1:8797/api/mlp2';
  const $=s=>document.querySelector(s), esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  let snapshot=null, selectedScenario=null, selectedFrame=1, currentFrame=null, timer=null, requestToken=0;
  const frameCache=new Map();
  const topCuts=[1,3,5,7,9];

  function switchTab(name){
    const is2=name==='mlp2';
    $('#tab-mlp1').classList.toggle('active',!is2);$('#tab-mlp2').classList.toggle('active',is2);
    $('#tab-mlp1').setAttribute('aria-selected',String(!is2));$('#tab-mlp2').setAttribute('aria-selected',String(is2));
    $('#mlp1-panel').hidden=is2;$('#mlp2-panel').hidden=!is2;
    $('#overview-model').textContent=is2?'MLP-2':'MLP-1';
    $('#overview-architecture').textContent=is2?'TRBN · 1 × 128 causal LSTM':'UAMSN · 2 × 128 LSTM';
    $('#overview-subtitle').textContent=is2
      ?'Temporal distributed beam ranking, conditioned on frozen MLP-1 path forecasts and time-aligned Digital Twin context.'
      :'MLP-1 · Uncertainty-Aware Multipath Survival Network. Track path-wise survival and future channel quality across independent Sionna RT scenarios.';
    sessionStorage.setItem('semanticTwinModelTab',name);
    requestAnimationFrame(()=>{if(snapshot){renderHistory(snapshot);renderEvaluation(snapshot);}if(is2 && currentFrame){drawTimeline(currentFrame);drawPathQuality(currentFrame.paths||[]);}});
  }

  async function get(path){const res=await fetch(API+path);const body=await res.json();if(!res.ok)throw Error(body.error||`API error ${res.status}`);return body;}
  async function post(path,payload={}){const res=await fetch(API+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const body=await res.json();if(!res.ok)throw Error(body.error||`API error ${res.status}`);return body;}
  function statusError(message){$('#mlp2-status').textContent='API OFFLINE';$('#mlp2-status').className='badge locked';$('#mlp2-blockers').textContent=message;}
  function renderBlockers(assets){const box=$('#mlp2-blockers');box.innerHTML=(assets.blockers||[]).map(x=>`<div>${esc(x)}</div>`).join('')||'<div>No blocking inputs reported.</div>';}
  function renderAssets(a,s){
    $('#mlp2-scenarios').textContent=String(a.scenario_count??0);$('#mlp2-paths').textContent=Number(a.path_observations||0).toLocaleString();
    $('#mlp2-label-count').textContent=Number(a.beam_label_records||0).toLocaleString();
    $('#mlp2-mlp1-state').textContent=a.mlp1_checkpoint?'READY':'MISSING';
    $('#mlp2-checkpoint-name').textContent=a.mlp1_checkpoint?String(a.mlp1_checkpoint).split(/[\\/]/).slice(-2).join('/'):'No best.pt found';
    const ready=a.status==='ready';$('#mlp2-status').textContent=ready?'DATA READY':'BEAM DATA MISSING';$('#mlp2-status').className=`badge ${ready?'mlp2-status-ready':'mlp2-status-blocked'}`;
    $('#mlp2-data-badge').textContent=ready?'READY':'UNAVAILABLE';$('#mlp2-data-badge').className=`badge ${ready?'mlp2-status-ready':'mlp2-status-blocked'}`;
    $('#mlp2-train').disabled=!s.can_train;
    $('#mlp2-train-message').textContent=s.can_train?'Prepared scenario-level beam-utility dataset is ready.':'Prepare beam utilities from the saved RT captures and frozen MLP-1 checkpoint.';
    renderBlockers(a);
    const scenarios=a.scenarios||[];const selector=$('#mlp2-scenario');const prior=selector.value;
    selector.innerHTML=scenarios.map(v=>`<option value="${esc(v.run_id)}">${esc(v.profile)} · ${esc(v.scenario_id)} · ${v.frames} frames</option>`).join('');
    if(scenarios.length){const oldRun=selectedScenario?.run_id;selectedScenario=scenarios.find(v=>v.run_id===prior)||scenarios[0];selector.value=selectedScenario.run_id;
      $('#mlp2-time').max=Math.max(1,selectedScenario.frames||1);if(Number($('#mlp2-time').value)>Number($('#mlp2-time').max))$('#mlp2-time').value=1;
      if(oldRun!==selectedScenario.run_id||!currentFrame||currentFrame.run_id!==selectedScenario.run_id)loadFrame(1);
    }else{selectedScenario=null;$('#mlp2-frame-title').textContent='No completed capture available';}
  }
  function renderHistory(s){const history=s.history||[];const c=$('#mlp2-loss-chart'),empty=$('#mlp2-loss-empty');empty.hidden=history.length>0;c.hidden=!history.length;if(!history.length)return;
    const ctx=c.getContext('2d'),w=c.clientWidth,h=130,dpr=devicePixelRatio||1;c.width=w*dpr;c.height=h*dpr;ctx.scale(dpr,dpr);ctx.clearRect(0,0,w,h);
    const series=[['train_ranking_loss','#e9edeb'],['validation_ranking_loss','#ffad5d']];const values=history.flatMap(x=>series.map(([k])=>x[k])).filter(Number.isFinite);if(!values.length)return;
    const min=Math.min(...values),max=Math.max(...values),range=Math.max(1e-9,max-min),x=i=>12+i*(w-24)/Math.max(1,history.length-1),y=v=>10+(max-v)/range*(h-28);
    for(const [key,color] of series){ctx.beginPath();history.forEach((row,i)=>{const val=row[key];if(!Number.isFinite(val))return;i?ctx.lineTo(x(i),y(val)):ctx.moveTo(x(i),y(val));});ctx.strokeStyle=color;ctx.lineWidth=1.8;ctx.stroke();}
    ctx.fillStyle='#98a0a1';ctx.font='9px monospace';ctx.fillText(`min ${min.toFixed(4)} · max ${max.toFixed(4)}`,12,h-5);
    const last=history.at(-1);const gates=last?.fusion_weights||{};const grad=last?.gradient_norms||{};
    $('#mlp2-diagnostics').innerHTML=`<div>Epoch ${last?.epoch??'—'} · LR ${Number.isFinite(last?.learning_rate)?last.learning_rate.toExponential(2):'—'} · ${Number.isFinite(last?.epoch_seconds)?last.epoch_seconds.toFixed(2)+' s':'—'} / epoch · ${Number.isFinite(last?.samples_per_second)?last.samples_per_second.toFixed(1)+' sequences/s':'—'}</div><div>Gradient norms: ${Object.entries(grad).map(([k,v])=>`${esc(k)} ${Number(v).toExponential(2)}`).join(' · ')||'not logged'}</div><div>Mean fusion gates: ${Object.entries(gates).map(([k,v])=>`${esc(k)} ${(100*v).toFixed(1)}%`).join(' · ')||'not logged'}</div><div>GPU utilization: ${last?.telemetry?.gpu_utilization_percent==null?'not available from this backend':esc(last.telemetry.gpu_utilization_percent)+'%'} · process memory: ${last?.telemetry?.gpu_memory_used_mb==null?'—':esc(last.telemetry.gpu_memory_used_mb)+' MB'}</div>`;
    drawAttention(last?.path_attention_by_trp||[]);
  }
  function drawAttention(rows){const c=$('#mlp2-attention-chart'),empty=$('#mlp2-attention-empty');const valid=Array.isArray(rows)&&rows.length&&rows[0]?.length;c.hidden=!valid;empty.hidden=!!valid;if(!valid)return;const ctx=c.getContext('2d'),w=c.clientWidth,h=100,dpr=devicePixelRatio||1;c.width=w*dpr;c.height=h*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);const R=rows.length,P=Math.max(...rows.map(r=>r.length)),cellW=Math.min(26,(w-64)/P),cellH=Math.min(24,(h-24)/R),ox=52,oy=8;rows.forEach((row,r)=>row.forEach((v,p)=>{const n=Math.max(0,Math.min(1,Number(v)||0));ctx.fillStyle=`rgb(${Math.round(25+55*n)},${Math.round(45+165*n)},${Math.round(50+190*n)})`;ctx.fillRect(ox+p*cellW,oy+r*cellH,Math.max(1,cellW-2),Math.max(1,cellH-2));}));ctx.fillStyle='#aab3b4';ctx.font='8px monospace';rows.forEach((_,r)=>ctx.fillText(`TRP ${r}`,5,oy+r*cellH+cellH/2+3));ctx.fillText('Path-token columns · color = mean attention weight',ox,oy+R*cellH+10);}
  function renderTopK(metrics,split){const c=$('#mlp2-topk-chart'),empty=$('#mlp2-topk-empty'),values=topCuts.map(k=>metrics?.[String(k)]?.topk_accuracy);const available=values.some(Number.isFinite);c.hidden=!available;empty.hidden=available;if(!available)return;
    const ctx=c.getContext('2d'),w=c.clientWidth,h=170,dpr=devicePixelRatio||1;c.width=w*dpr;c.height=h*dpr;ctx.scale(dpr,dpr);ctx.clearRect(0,0,w,h);const left=36,bottom=28,plotH=h-40,plotW=w-left-12;
    ctx.font='9px monospace';ctx.fillStyle='#8f9899';for(let q=0;q<=1;q+=.25){const y=bottom+plotH*(1-q);ctx.fillText(`${Math.round(q*100)}%`,2,y+3);ctx.strokeStyle='#263033';ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(w-8,y);ctx.stroke();}
    const pts=[];topCuts.forEach((k,i)=>{const v=metrics?.[String(k)]?.topk_accuracy;if(!Number.isFinite(v))return;const x=left+i*plotW/(topCuts.length-1),y=bottom+plotH*(1-v);pts.push([x,y]);ctx.fillStyle='#dbe4e4';ctx.fillText(`Top-${k}`,x-15,h-7);});
    if(pts.length){ctx.beginPath();pts.forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p));ctx.strokeStyle=split==='test'?'#ffad5d':'#91deea';ctx.lineWidth=2;ctx.stroke();for(const [x,y] of pts){ctx.fillStyle=split==='test'?'#ffad5d':'#91deea';ctx.beginPath();ctx.arc(x,y,3,0,2*Math.PI);ctx.fill();}}
  }
  function renderEvaluation(s){const split=$('#mlp2-split').value;const result=s.results?.[split];if(!result){renderTopK({},split);drawUtility({});$('#mlp2-confusion').textContent='Confusion matrix unavailable until this split has actual MLP-2 predictions and future beam labels.';const valEl=$(`#mlp2-${split==='test'?'test':'validation'}-results`);if(valEl)valEl.textContent='No evaluation results are available for this split.';return;}
    renderTopK(result.top_k,split);const cm=result.confusion_matrix;
    const holder=$('#mlp2-confusion');if(Array.isArray(cm)&&cm.length){const can=document.createElement('canvas');can.className='confusion-canvas';can.width=520;can.height=520;can.title='Rows: utility-optimal flattened TRP-beam candidate; columns: predicted top-ranked candidate.';holder.replaceChildren(can);const ctx=can.getContext('2d');const n=cm.length,max=Math.max(1,...cm.flat());for(let y=0;y<n;y++)for(let x=0;x<n;x++){const v=cm[y][x]/max;ctx.fillStyle=`rgb(${Math.round(24+70*v)},${Math.round(35+155*v)},${Math.round(39+166*v)})`;ctx.fillRect(x*520/n,y*520/n,Math.ceil(520/n),Math.ceil(520/n));}}else holder.textContent='Confusion matrix unavailable: this split has no candidate predictions.';
    const util=result.top_k||{};drawUtility(util);
    const valEl=$(`#mlp2-${split==='test'?'test':'validation'}-results`);if(valEl)valEl.innerHTML=`<strong>${split.toUpperCase()}</strong> · ${result.count} sequences<br>Listwise loss: ${Number.isFinite(result.loss)?result.loss.toFixed(4):'—'}<br>`+topCuts.map(k=>{const m=util[String(k)];return m?`Top-${k} hit ${(100*m.topk_accuracy).toFixed(1)}% · mean utility@${k} ${m.mean_utility_at_k.toFixed(3)} / ideal ${m.oracle_mean_utility_at_k.toFixed(3)} bit/s/Hz`:''}).filter(Boolean).join('<br>');
  }
  function drawUtility(data){const c=$('#mlp2-utility-chart'),empty=$('#mlp2-utility-empty'),has=topCuts.some(k=>Number.isFinite(data?.[String(k)]?.mean_utility_at_k));c.hidden=!has;empty.hidden=has;if(!has)return;const ctx=c.getContext('2d'),w=c.clientWidth,h=170,dpr=devicePixelRatio||1;c.width=w*dpr;c.height=h*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);const vals=topCuts.flatMap(k=>[data[String(k)]?.mean_utility_at_k,data[String(k)]?.oracle_mean_utility_at_k]).filter(Number.isFinite),max=Math.max(1e-9,...vals);for(const [key,color] of [['mean_utility_at_k','#88d8e7'],['oracle_mean_utility_at_k','#ffad5d']]){ctx.beginPath();let started=false;topCuts.forEach((k,i)=>{const v=data[String(k)]?.[key];if(!Number.isFinite(v))return;const x=20+i*(w-40)/4,y=h-24-(h-42)*v/max;if(started)ctx.lineTo(x,y);else{ctx.moveTo(x,y);started=true;}});ctx.strokeStyle=color;ctx.lineWidth=2;ctx.stroke();}ctx.fillStyle='#9ca5a6';ctx.font='8px monospace';ctx.fillText('Mean utility per selected candidate (bit/s/Hz)',12,12);topCuts.forEach((k,i)=>ctx.fillText(`K=${k}`,14+i*(w-40)/4,h-7));ctx.fillStyle='#88d8e7';ctx.fillText('Predicted ranking',12,26);ctx.fillStyle='#ffad5d';ctx.fillText('Utility oracle',120,26);}
  function renderResults(s){const can=!!s.can_evaluate;$('#mlp2-eval-lock').textContent=can?'BEST CHECKPOINT READY':'LOCKED UNTIL MLP-2 CHECKPOINT EXISTS';$('#mlp2-eval-lock').classList.toggle('ready',can);$('#mlp2-validate').disabled=!can;$('#mlp2-test').disabled=!can;renderEvaluation(s);}
  function render(s){snapshot=s;const active=['training','preparing','evaluating','stopping'].includes(s.status);$('#mlp2-job-title').textContent=s.message||'MLP-2 status';$('#mlp2-epoch').textContent=`Epoch ${s.epoch||0} / ${s.epochs||0}`;$('#mlp2-batch-readout').textContent=`Batch ${s.batch||0} / ${s.batches||0}`;$('#mlp2-percent').textContent=s.progress==null?'—':`${Math.round(s.progress*100)}%`;
    $('#mlp2-progress').classList.toggle('active',active);$('#mlp2-progress').classList.toggle('indeterminate',s.progress_mode==='indeterminate'&&active);if(s.progress!=null)$('#mlp2-progress-fill').style.transform=`scaleX(${Math.max(0,Math.min(1,s.progress))})`;
    $('#mlp2-pause').disabled=s.status!=='training';$('#mlp2-pause').textContent=s.status==='paused'?'Resume':'Pause';$('#mlp2-stop').disabled=!['training','paused'].includes(s.status);
    renderAssets(s.assets||{},s);renderHistory(s);renderResults(s);renderCheckpoints();
  }
  async function refresh(){try{render(await get('/status'))}catch(e){statusError(`MLP-2 service unavailable: ${e.message}. Start or restart mlp1_server.py.`)}}
  async function renderCheckpoints(){try{const data=await get('/checkpoints');const el=$('#mlp2-checkpoints');el.innerHTML=data.checkpoints?.length?data.checkpoints.map(p=>`<div class="scenario-chip"><i></i>${esc(p.name)} · ${(p.bytes/1048576).toFixed(1)} MB</div>`).join(''):'No MLP-2 checkpoints available.';const summary=snapshot?.training_summary;$('#mlp2-checkpoint-summary').textContent=summary?.best_epoch?`Best validation checkpoint: epoch ${summary.best_epoch} · loss ${Number(summary.best_validation_ranking_loss).toFixed(5)} · ${summary.early_stopped?'stopped by validation patience':summary.stop_requested?'manually stopped':'epoch limit reached'}.`:'No completed best MLP-2 checkpoint or early-stopping record exists.'}catch{}}

  const c=$('#mlp2-twin-canvas'),ctx=c.getContext('2d');
  function drawTimeline(frame){if(!frame||!ctx)return;const dpr=devicePixelRatio||1,w=c.clientWidth,h=420;c.width=w*dpr;c.height=h*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#111719';ctx.fillRect(0,0,w,h);
    const sx=Math.min((w*.74)/205,(h*.72)/170),origin={x:w*.57,y:h*.61};
    const project=(x,z,y=0)=>({x:origin.x+(x-z)*sx*.7,y:origin.y+(x+z)*sx*.34-y*sx*.95});
    const poly=(pts,fill,stroke='#627174')=>{ctx.beginPath();pts.forEach((v,i)=>{const p=project(...v);i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y)});ctx.closePath();ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle=stroke;ctx.lineWidth=1;ctx.stroke();};
    poly([[-75,-58,0],[75,-58,0],[75,58,0],[-75,58,0]],'#141c1f','#485558');
    ctx.strokeStyle='#253033';ctx.lineWidth=.6;for(let x=-72;x<=72;x+=12){const a=project(x,-58,0),b=project(x,58,0);ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke()}for(let z=-54;z<=54;z+=12){const a=project(-75,z,0),b=project(75,z,0);ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke()}
    const scene=frame.frame||{},buildings=scene.buildings_json||[],roadsX=scene.roads_x_json||[],roadsZ=scene.roads_z_json||[];
    for(const z of roadsZ){const a=project(-75,z-4,0),b=project(75,z+4,0),q=project(75,z-4,0),r=project(-75,z+4,0);poly([[-75,z-4,0],[75,z-4,0],[75,z+4,0],[-75,z+4,0]],'#273236','#5b696c')}
    for(const x of roadsX)poly([[x-4,-58,0],[x+4,-58,0],[x+4,58,0],[x-4,58,0]],'#273236','#5b696c');
    for(const b of buildings){const x=Number(b.x),z=Number(b.z),bw=Number(b.width),bd=Number(b.depth),bh=Number(b.height),x1=x-bw/2,x2=x+bw/2,z1=z-bd/2,z2=z+bd/2;poly([[x1,z1,bh],[x2,z1,bh],[x2,z2,bh],[x1,z2,bh]],'#a8b3b4','#e0e5e5');poly([[x1,z2,0],[x2,z2,0],[x2,z2,bh],[x1,z2,bh]],'#5f6c6f','#c5cecf');poly([[x2,z1,0],[x2,z2,0],[x2,z2,bh],[x2,z1,bh]],'#3f4d51','#a6b1b3');}
    const nodes=scene.radio_nodes_json||[],vehicles=scene.all_vehicles_json||[],target=String(scene.target_vehicle_id);
    const nodeMap=new Map(nodes.map(n=>[String(n.id),n]));
    // Draw recorded Sionna paths from their recorded TX and UE endpoints and any saved interaction vertices.
    for(const path of frame.paths||[]){if($('#mlp2-trp-filter').value!=='all'&&String(path.tx_id)!==$('#mlp2-trp-filter').value)continue;const tx=nodeMap.get(String(path.tx_id)),ue=vehicles.find(v=>String(v.id)===String(path.rx_id));if(!tx||!ue)continue;const pts=[[Number(tx.x),Number(tx.z),Number(tx.y)||0],...(path.vertices_xyz_json||[]).map(v=>[Number(v[0]),Number(v[1]),Number(v[2])]),[Number(ue.x),Number(ue.z),Number(ue.y)||0]];if(pts.length<2)continue;ctx.beginPath();pts.forEach((v,i)=>{const p=project(...v);i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y)});ctx.strokeStyle='#76d8e8';ctx.globalAlpha=.38;ctx.lineWidth=1;ctx.stroke();ctx.globalAlpha=1;}
    for(const n of nodes){const p=project(Number(n.x),Number(n.z),Number(n.y)||0);ctx.fillStyle='#f1f3f2';ctx.fillRect(p.x-3,p.y-4,6,6);ctx.strokeStyle='#f1f3f2';ctx.beginPath();ctx.moveTo(p.x,p.y+1);ctx.lineTo(p.x,p.y-9);ctx.stroke()}
    for(const v of vehicles){const p=project(Number(v.x),Number(v.z),Number(v.y)||0);const isTarget=String(v.id)===target;ctx.save();ctx.translate(p.x,p.y);ctx.rotate(-(Number(v.heading_rad)||0)*.5);ctx.fillStyle=isTarget?'#36c5df':'#c1c9ca';ctx.strokeStyle=isTarget?'#c2f5ff':'#eff2f2';ctx.lineWidth=isTarget?1.5:.7;ctx.fillRect(-5,-3,10,6);ctx.strokeRect(-5,-3,10,6);ctx.restore();}
    ctx.fillStyle='#aab5b6';ctx.font='9px monospace';ctx.fillText(`${frame.paths?.length||0} actual path records · frame ${scene.frame_index??'—'}`,12,h-12);
  }
  function renderFrame(data){currentFrame=data;const f=data.frame;const pos=f.target_position_m||[];const vel=f.target_velocity_mps||[];const pathRows=data.paths||[];
    $('#mlp2-frame-title').textContent=`${data.scenario_profile} · ${f.frame_index} · UE ${f.target_vehicle_id}`;$('#mlp2-frame-clock').textContent=`${Number(f.timestamp_sim_s).toFixed(2)} s sim`;
    $('#mlp2-time-value').textContent=`${f.frame_index} / ${selectedScenario?.frames||'—'}`;
    $('#mlp2-telemetry').innerHTML=`<div class="metric-row"><span>UE position (x, y, z)</span><b>${pos.map(v=>Number(v).toFixed(2)).join(', ')} m</b></div><div class="metric-row"><span>UE velocity</span><b>${vel.map(v=>Number(v).toFixed(2)).join(', ')} m/s</b></div><div class="metric-row"><span>Heading</span><b>${(Number(f.target_heading_rad)||0).toFixed(3)} rad</b></div><div class="metric-row"><span>TRPs / vehicles / paths</span><b>${f.radio_node_count} / ${f.traffic_json?.active_count??'—'} / ${pathRows.length}</b></div><div class="metric-row"><span>Sionna RT</span><b>${esc(data.sionna_rt_version)} · ${Number(f.frequency_hz/1e9).toFixed(1)} GHz</b></div><div class="metric-row"><span>Beam inference</span><b>Use Run prediction for held-out beam scores</b></div>`;
    const sel=$('#mlp2-trp-filter'),ids=[...new Set(pathRows.map(p=>String(p.tx_id)))],old=sel.value;sel.innerHTML='<option value="all">All available TRPs</option>'+ids.map(id=>`<option value="${esc(id)}">${esc(id)}</option>`).join('');if(ids.includes(old))sel.value=old;
    drawTimeline(data);drawPathQuality(pathRows);
  }
  function drawPathQuality(paths) {
    const canvas = $('#mlp2-radio-chart');
    const scale = $('#mlp2-radio-scale');
    const empty = $('#mlp2-radio-empty');
    const hasPaths = paths.length > 0;
    canvas.hidden = scale.hidden = !hasPaths;
    empty.hidden = hasPaths;
    if (!hasPaths) return;

    const values = paths.map(path => 20 * Math.log10(Math.max(1e-15, Number(path.coefficient_magnitude) || 0)));
    const min = Math.min(...values);
    const max = Math.max(...values);
    scale.textContent = `20 log10(|path coefficient|) · min ${min.toFixed(1)} dB / max ${max.toFixed(1)} dB`;

    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width <= 32 || !height) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const baseline = height - 25;
    const slotWidth = (width - 32) / paths.length;
    const barWidth = slotWidth - Math.min(3, slotWidth * .2);
    const range = Math.max(1, max - min);
    ctx.font = '8px monospace';
    values.forEach((value, index) => {
      const x = 16 + index * slotWidth;
      const barHeight = 20 + (baseline - 28) * (value - min) / range;
      ctx.fillStyle = '#85dbe8';
      ctx.fillRect(x, baseline - barHeight, barWidth, barHeight);

      const label = String(paths[index].tx_id).replace('node-', 'N');
      if (ctx.measureText(label).width <= barWidth) {
        ctx.fillStyle = '#909a9b';
        ctx.fillText(label, x, height - 9);
      }
    });
  }
  async function loadFrame(index){if(!selectedScenario)return;selectedFrame=Number(index);$('#mlp2-time').value=String(selectedFrame);const key=`${selectedScenario.run_id}:${selectedFrame}`;const token=++requestToken;try{const data=frameCache.get(key)||await get(`/timeline?run_id=${encodeURIComponent(selectedScenario.run_id)}&frame=${selectedFrame}`);if(token!==requestToken)return;frameCache.set(key,data);renderFrame(data)}catch(e){$('#mlp2-frame-title').textContent='Frame unavailable';$('#mlp2-frame-note').textContent=e.message;}}

  $('#tab-mlp1').addEventListener('click',()=>switchTab('mlp1'));$('#tab-mlp2').addEventListener('click',()=>switchTab('mlp2'));
  $('#mlp2-refresh').onclick=refresh;$('#mlp2-checkpoints-refresh').onclick=renderCheckpoints;
  $('#mlp2-prepare').onclick=async()=>{try{await post('/prepare',{seed:Number($('#mlp2-seed').value)});await refresh()}catch(e){statusError(e.message)}};
  $('#mlp2-train').onclick=async()=>{try{await post('/start',{epochs:+$('#mlp2-epochs').value,batch_size:+$('#mlp2-batch').value,learning_rate:+$('#mlp2-lr').value,optimizer:$('#mlp2-optimizer').value,seed:+$('#mlp2-seed').value,device:$('#mlp2-device').value,early_stopping_patience:+$('#mlp2-patience').value});await refresh()}catch(e){statusError(e.message)}};
  $('#mlp2-pause').onclick=()=>post(snapshot?.status==='paused'?'/resume':'/pause').then(refresh).catch(e=>statusError(e.message));$('#mlp2-stop').onclick=()=>post('/stop').then(refresh).catch(e=>statusError(e.message));
  $('#mlp2-validate').onclick=()=>post('/validate').then(refresh).catch(e=>statusError(e.message));$('#mlp2-test').onclick=()=>post('/test').then(refresh).catch(e=>statusError(e.message));
  $('#mlp2-split').onchange=()=>snapshot&&renderEvaluation(snapshot);$('#mlp2-scenario').onchange=()=>{selectedScenario=snapshot?.assets?.scenarios?.find(x=>x.run_id===$('#mlp2-scenario').value)||null;$('#mlp2-time').max=selectedScenario?.frames||1;frameCache.clear();loadFrame(1)};
  $('#mlp2-time').oninput=()=>loadFrame(Number($('#mlp2-time').value));$('#mlp2-trp-filter').onchange=()=>currentFrame&&drawTimeline(currentFrame);window.addEventListener('resize',()=>{if(currentFrame){drawTimeline(currentFrame);drawPathQuality(currentFrame.paths||[]);}snapshot&&renderHistory(snapshot)});
  $('#mlp2-play').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('#mlp2-play').textContent='Play';return}$('#mlp2-play').textContent='Pause';timer=setInterval(()=>{const max=Number($('#mlp2-time').max);const n=Number($('#mlp2-time').value);if(n>=max){clearInterval(timer);timer=null;$('#mlp2-play').textContent='Play';return}loadFrame(n+1)},900)};
  $('#mlp2-reset').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('#mlp2-play').textContent='Play'}loadFrame(1)};
  switchTab(sessionStorage.getItem('semanticTwinModelTab')||'mlp1');refresh();setInterval(refresh,5000);
})();
