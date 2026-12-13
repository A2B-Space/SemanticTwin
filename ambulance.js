(() => {
  const $ = id => document.getElementById(id);
  const data = window.ambulanceData;
  if (!data?.episodes?.length) {
    const error = $('replay-error');
    error.textContent = 'Replay data is unavailable. Reload the page to try again.';
    error.hidden = false;
    return;
  }

  const scene = {
    roadsX: [-48,-24,0,24,48], roadsZ: [-36,-18,0,18,36],
    buildings: [
      {x:-36,z:-27,w:11,d:9,h:12}, {x:12,z:-27,w:12,d:10,h:18},
      {x:-12,z:9,w:13,d:10,h:18}, {x:36,z:27,w:12,d:10,h:16}
    ],
    nodes: []
  };
  const display = $('scene-canvas');
  const canvas3d = $('city-3d');
  const ctx = display.getContext('2d');
  const camera = $('camera-mode');
  const policy = $('replay-policy');
  const budget = $('replay-budget');
  const episode = $('replay-episode');
  const slider = $('replay-frame');
  let city;
  try { city = window.createNightCity(canvas3d, scene); } catch { city = null; }
  if (!city) camera.value = 'map';
  const blue = '#62d1e3', amber = '#ffad66';
  let frames = [], cars = [], links = [], active, timer = null, yaw = -.16, zoom = .88, drag;

  data.episodes.forEach((item, i) => {
    const number = String(i + 1).padStart(2, '0');
    episode.add(new Option('Episode ' + number + ' · ' + (item.frames[0][1] - item.frames[0][0]) + ' slots', i));
  });

  const card = $('replay-vehicles');
  const vehicleDisplays = ['A', 'B'].map(name => {
    const tile = document.createElement('div');
    const title = document.createElement('strong');
    const link = document.createElement('span');
    const status = document.createElement('small');
    tile.append(title, link, document.createElement('br'), status);
    card.append(tile);
    return {tile,title,link,status,name};
  });

  function pause() {
    clearInterval(timer);
    timer = null;
    $('replay-play').textContent = 'Play';
  }
  function chooseEpisode() {
    pause();
    frames = data.replays[policy.value + ':' + budget.value][Number(episode.value)];
    slider.max = frames.length;
    slider.value = 1;
    renderSlot();
  }

  function renderSlot() {
    const index = Number(slider.value) - 1;
    const frame = frames[index];
    $('replay-slot').textContent = frame.slot + ' / ' + frames.length;
    scene.nodes.length = 0;
    links = [];
    const nodes = new Map();
    cars = frame.vehicles.map((v, i) => {
      const [x,z] = v.position;
      const [dx,dz] = v.heading;
      v.nodes.forEach(([nx,nz,ny]) => nodes.set(nx + ':' + nz, {x:nx,y:ny - 2,z:nz}));
      const [nx,nz,ny] = v.nodes[v.node - 1];
      links.push({from:[nx,ny,nz],to:[x,1.85,z],color:v.priority?[1,.58,.26]:[.33,.83,.92]});
      if (v.priority) active = i;
      const d = vehicleDisplays[i];
      d.tile.className = 'replay-vehicle' + (v.priority ? ' priority' : '');
      d.title.textContent = 'Ambulance ' + d.name + (v.priority ? ' · High priority' : '');
      d.link.textContent = 'Node ' + v.node + ' · Beam ' + v.beam + ' · ' + v.utility.toFixed(2) + ' bit/s/Hz';
      d.status.textContent = (v.probed ? '3 candidates probed' : 'Held beam · age ' + v.age + (v.age === 1 ? ' slot' : ' slots')) + (v.outage ? ' · Below threshold' : '');
      return {id:i,x,z,dir:{x:dx,z:dz},priority:v.priority,ambulance:true};
    });
    scene.nodes.push(...nodes.values());
    const probeCount = frames.slice(0, index + 1).filter(f => f.vehicles.some(v => v.probed)).length * data.shortlist;
    $('replay-probes').textContent = probeCount + ' candidate probes so far · outage below ' + data.threshold + ' bit/s/Hz';
    draw();
  }

  function drawMap() {
    const width = display.clientWidth, height = display.clientHeight;
    const scale = Math.min(width/172,height/135) * zoom;
    const x = value => width/2 + value*scale;
    const z = value => height/2 + value*scale;
    ctx.fillStyle = '#101820';
    ctx.fillRect(0,0,width,height);
    ctx.fillStyle = '#28343a';
    scene.roadsX.forEach(road => ctx.fillRect(x(road-4),z(-64),8*scale,128*scale));
    scene.roadsZ.forEach(road => ctx.fillRect(x(-82),z(road-4),164*scale,8*scale));
    ctx.strokeStyle = '#617079';
    ctx.setLineDash([3,6]);
    for (const road of scene.roadsX) {
      ctx.beginPath();ctx.moveTo(x(road),z(-64));ctx.lineTo(x(road),z(64));ctx.stroke();
    }
    for (const road of scene.roadsZ) {
      ctx.beginPath();ctx.moveTo(x(-82),z(road));ctx.lineTo(x(82),z(road));ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.fillStyle = '#46575f';
    scene.buildings.forEach(b => ctx.fillRect(x(b.x-b.w/2),z(b.z-b.d/2),b.w*scale,b.d*scale));
    ctx.setLineDash([3,4]);
    links.forEach(({from,to}, i) => {
      ctx.strokeStyle = cars[i].priority ? amber : blue;
      ctx.beginPath();ctx.moveTo(x(from[0]),z(from[2]));ctx.lineTo(x(to[0]),z(to[2]));ctx.stroke();
    });
    ctx.setLineDash([]);
    scene.nodes.forEach(n => {
      ctx.fillStyle='#f4f7f7';ctx.fillRect(x(n.x)-3,z(n.z)-3,6,6);
    });
    cars.forEach(c => {
      ctx.save();ctx.translate(x(c.x),z(c.z));ctx.rotate(Math.atan2(c.dir.z,c.dir.x));
      ctx.fillStyle='#e8ece9';ctx.fillRect(-6,-3,12,6);
      ctx.fillStyle=c.priority ? amber : blue;ctx.fillRect(-3,-1,6,2);ctx.fillRect(-1,-3,2,6);
      ctx.restore();
      ctx.font='bold 11px system-ui';ctx.fillText(c.id===0?'A':'B',x(c.x)+8,z(c.z)-6-c.id*10);
    });
  }

  function draw() {
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const width = display.clientWidth, height = display.clientHeight;
    if (!width || !height || !ctx) return;
    display.width = Math.round(width*ratio);
    display.height = Math.round(height*ratio);
    ctx.setTransform(ratio,0,0,ratio,0,0);
    const in3D = city && camera.value !== 'map' && city.draw({
      cars,targetCarId:active,nodeCount:scene.nodes.length,yaw,zoom,mode:camera.value,links
    });
    canvas3d.style.visibility = in3D ? 'visible' : 'hidden';
    $('replay-renderer').textContent = in3D ? 'WEBGL2 VIEWPORT' : 'OVERHEAD VIEW';
    if (!in3D) {
      drawMap();
      return;
    }
    // Use the shared renderer's projection for the call signs.
    const bounds = display.getBoundingClientRect();
    const positions = cars.map(car => city.screenPosition(car.id));
    const overlap = positions.every(Boolean) && Math.hypot(
      positions[0].x-positions[1].x, positions[0].y-positions[1].y
    ) < 40;
    cars.forEach((car, i) => {
      const p = positions[i];
      if (!p) return;
      const x = p.x-bounds.left, y = p.y-bounds.top;
      const labelY = y - 12 - (overlap ? i*15 : 0);
      ctx.font = 'bold 11px system-ui';
      ctx.fillStyle = car.priority ? amber : blue;
      ctx.strokeStyle = ctx.fillStyle;
      ctx.beginPath();
      ctx.moveTo(x+3,y-3);ctx.lineTo(x+9,labelY+3);ctx.stroke();
      ctx.fillText(i === 0 ? 'AMB A' : 'AMB B', x+11, labelY);
    });
  }

  [policy,budget,episode].forEach(select => select.addEventListener('change',chooseEpisode));
  slider.oninput = renderSlot;
  $('replay-reset').onclick = () => { pause(); slider.value = 1; renderSlot(); };
  $('replay-play').onclick = () => {
    if (timer) return pause();
    if (Number(slider.value) >= frames.length) { slider.value = 1; renderSlot(); }
    $('replay-play').textContent = 'Pause';
    timer = setInterval(() => {
      slider.stepUp();
      renderSlot();
      if (Number(slider.value) === frames.length) pause();
    }, 750);
  };
  $('replay-home').onclick = () => { yaw = -.16; zoom = .88; draw(); };
  camera.onchange = draw;
  display.onpointerdown = event => { drag=event.clientX; display.setPointerCapture(event.pointerId); };
  display.onpointermove = event => {
    if (drag === undefined || camera.value === 'map') return;
    yaw += (event.clientX-drag)*.008;drag=event.clientX;draw();
  };
  display.onpointerup = display.onpointercancel = display.onlostpointercapture = () => { drag=undefined; };
  display.addEventListener('wheel', event => {
    if (camera.value === 'map') return;
    event.preventDefault();
    zoom = Math.max(.7,Math.min(1.5,zoom-event.deltaY*.0007));draw();
  },{passive:false});
  new ResizeObserver(draw).observe(display.parentElement);

  window.bindResearchCsv({
    key:'semantic-twin-ambulance-csv', save:$('replay-save'), current:$('replay-download'),
    saved:$('replay-saved'), status:$('replay-csv-status'),
    snapshot:() => {
      const index = Number(episode.value);
      const rows = frames.flatMap(frame => frame.vehicles.map((v, i) => ({
        episode:index+1, policy:policy.value, probe_period_slots:Number(budget.value),
        slot:frame.slot, ambulance:i===0?'A':'B', high_priority:v.priority,
        probes:v.probed?data.shortlist:0, node:v.node, beam:v.beam,
        utility_bits_per_s_hz:v.utility, outage:v.outage, age_slots:v.age,
        source_run:data.episodes[index].runs[i], source_frame:v.source_frame, source_sim_time_s:v.source_time
      })));
      return {name:'ambulance-episode-'+(index+1)+'-'+policy.value+'-period-'+budget.value+'.csv', rows};
    }
  });
  chooseEpisode();
})();
