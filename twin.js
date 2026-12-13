(() => {
  const canvas = document.querySelector('#scene-canvas');
  const ctx = canvas.getContext('2d', { alpha: false, desynchronized: true });
  const slider = document.querySelector('#node-slider');
  const carSlider = document.querySelector('#car-slider');
  const nodeCaption = document.querySelector('#node-caption');
  const nodeValue = document.querySelector('#node-count');
  const carCountValue = document.querySelector('#car-count');
  const carTargetValue = document.querySelector('#car-target');
  const meter = document.querySelector('#traffic-meter-fill');
  const loading = document.querySelector('#scene-loading');
  const error = document.querySelector('#scene-error');
  const homeButton = document.querySelector('#view-home');
  const rotateButton = document.querySelector('#view-rotate');
  const targetSelect = document.querySelector('#target-car-select');
  const acquisition = { socket: null, active: false, paused: false, waitingFrame: false, startedAt: 0, lastFrameAt: -Infinity, duration: 60, interval: 1 };
  const acqStatus = document.querySelector('#acq-status');
  const acqProgress = document.querySelector('#acq-progress');
  const acqOutput = document.querySelector('#acq-output');
  const acqStart = document.querySelector('#acq-start');
  const profiles = ['balanced','dense','sparse'];
  let batchIndex = 0;
  let batchRunning = false;
  const acqPause = document.querySelector('#acq-pause');
  const acqStop = document.querySelector('#acq-stop');

  if (!ctx) {
    if (loading) loading.classList.add('hidden');
    if (error) error.hidden = false;
    return;
  }

  const roadsX = [-48, -24, 0, 24, 48];
  const roadsZ = [-36, -18, 0, 18, 36];
  const buildings = [
    { x: -36, z: -27, w: 11, d: 9, h: 12 },
    { x: 12, z: -27, w: 12, d: 10, h: 18 },
    { x: -12, z: 9, w: 13, d: 10, h: 18 },
    { x: 36, z: 27, w: 12, d: 10, h: 16 },
  ];
  const nodes = makeNodeLocations();
  let nodeCount = Number(slider.value);
  let targetCars = Number(carSlider.value);
  let yaw = -.16;
  let zoom = 1;
  let autoRotate = false;
  let isDragging = false;
  let lastPointer = null;
  let previousTime = performance.now();
  let elapsed = 0;
  let lastUiUpdate = 0;
  let carSeed = (Date.now() ^ Math.floor(Math.random() * 0xffffffff)) >>> 0;
  const random = () => { carSeed = (carSeed * 1664525 + 1013904223) >>> 0; return carSeed / 4294967296; };
  const cars = [];
  const junctionLocks = new Map();
  let nextCarId = 0;
  let targetCarId = null;
  const laneOffset = 1.55;
  const turnInset = 4.2;
  const directions = [{x:1,z:0},{x:0,z:1},{x:-1,z:0},{x:0,z:-1}];
  const rightOf = dir => ({x:dir.z,z:-dir.x});
  const roadKey = (dir,x,z) => dir.x ? `H:${Math.round(z*10)}` : `V:${Math.round(x*10)}`;
  const nodeKey = (ix,iz) => `${ix}:${iz}`;
  const pointAlong = (center,dir,distance,side=0) => {
    const right=rightOf(dir);
    return {x:center.x+dir.x*distance+right.x*side,z:center.z+dir.z*distance+right.z*side};
  };
  const distanceBetween = (a,b) => Math.hypot(b.x-a.x,b.z-a.z);

  function lineSegment(from,to,kind) {
    return {type:'line',from:{x:from.x,z:from.z},to:{x:to.x,z:to.z},length:distanceBetween(from,to),progress:0,kind};
  }
  function startApproach(car) {
    const center={x:roadsX[car.ix],z:roadsZ[car.iz]};
    const stop=pointAlong(center,car.dir,-turnInset,laneOffset);
    car.junction=nodeKey(car.ix,car.iz);
    car.segment=lineSegment(car,stop,'junction');
    car.roadKey=roadKey(car.dir,stop.x,stop.z);
    car.phase='line';
  }
  function startExitLeg(car) {
    const right=rightOf(car.dir);
    const edge=car.dir.x ? {x:car.dir.x*77,z:roadsZ[car.iz]+right.z*laneOffset} : {x:roadsX[car.ix]+right.x*laneOffset,z:car.dir.z*60};
    car.segment=lineSegment(car,edge,'edge');
    car.roadKey=roadKey(car.dir,edge.x,edge.z);
    car.phase='line';
  }
  function setFollowingIntersection(car) {
    const nextIx=car.ix+car.dir.x;
    const nextIz=car.iz+car.dir.z;
    if(nextIx>=0&&nextIx<roadsX.length&&nextIz>=0&&nextIz<roadsZ.length){car.ix=nextIx;car.iz=nextIz;startApproach(car);}
    else startExitLeg(car);
  }
  function randomTurn(car) {
    const left={x:-car.dir.z,z:car.dir.x};
    const right=rightOf(car.dir);
    const choices=[car.dir,left,right].filter(dir=>{
      const ix=car.ix+dir.x,iz=car.iz+dir.z;
      return ix>=0&&ix<roadsX.length&&iz>=0&&iz<roadsZ.length;
    });
    if(!choices.length)return car.dir;
    return choices[Math.floor(random()*choices.length)];
  }
  function cubicPoint(segment,t) {
    const u=1-t;
    const a=u*u*u,b=3*u*u*t,c=3*u*t*t,d=t*t*t;
    return {x:a*segment.p0.x+b*segment.p1.x+c*segment.p2.x+d*segment.p3.x,z:a*segment.p0.z+b*segment.p1.z+c*segment.p2.z+d*segment.p3.z};
  }
  function cubicLength(segment) {
    let length=0,previous=segment.p0;
    for(let i=1;i<=12;i++){const point=cubicPoint(segment,i/12);length+=distanceBetween(previous,point);previous=point;}
    return length;
  }
  function startTurn(car,outDir) {
    const center={x:roadsX[car.ix],z:roadsZ[car.iz]};
    const inRight=rightOf(car.dir),outRight=rightOf(outDir);
    const lanePoint=(dir,right,along)=>({x:center.x+dir.x*along+right.x*laneOffset,z:center.z+dir.z*along+right.z*laneOffset});
    const segment={type:'curve',p0:{x:car.x,z:car.z},p1:lanePoint(car.dir,inRight,0),p2:lanePoint(outDir,outRight,0),p3:lanePoint(outDir,outRight,turnInset),progress:0,turnDirection:outDir};
    segment.length=cubicLength(segment);
    car.segment=segment;
    car.phase='curve';
  }
  function finishCurve(car) {
    junctionLocks.delete(car.junction);
    car.dir=car.segment.turnDirection;
    car.ix+=car.dir.x;
    car.iz+=car.dir.z;
    setFollowingIntersection(car);
  }

  function makeEntryCandidates() {
    const entries=[];
    for(let iz=0;iz<roadsZ.length;iz++) for(const sx of [-1,1]) {
      const dir={x:sx,z:0},right=rightOf(dir);
      entries.push({x:sx>0?-74.2:74.2,z:roadsZ[iz]+right.z*laneOffset,dir,ix:sx>0?0:roadsX.length-1,iz,entry:`H:${iz}:${sx}`});
    }
    for(let ix=0;ix<roadsX.length;ix++) for(const sz of [-1,1]) {
      const dir={x:0,z:sz},right=rightOf(dir);
      entries.push({x:roadsX[ix]+right.x*laneOffset,z:sz>0?-56.2:56.2,dir,ix,iz:sz>0?0:roadsZ.length-1,entry:`V:${ix}:${sz}`});
    }
    return entries;
  }
  const entries=makeEntryCandidates();
  function addCar(entry) {
    const car={id:nextCarId++,x:entry.x,z:entry.z,dir:{...entry.dir},ix:entry.ix,iz:entry.iz,entry:entry.entry,age:0,baseSpeed:2.8+random()*.5,velocity:0,glow:.75+random()*.25,phase:'line',wait:0};
    startApproach(car);
    cars.push(car);
    if(targetCarId===null)targetCarId=car.id;
  }
  const initialEntries=[...entries].sort(()=>random()-.5).slice(0,10);
  initialEntries.forEach(addCar);

  function resize() {
    const bounds = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 1.25);
    canvas.width = Math.max(1, Math.round(bounds.width * dpr));
    canvas.height = Math.max(1, Math.round(bounds.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw(performance.now(), true);
  }

  function project(x, y, z) {
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const rx = x * c - z * s;
    const rz = x * s + z * c;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const scale = Math.min(width * .70 / (266 * .72), height * .75 / (116 * .36 + 28 * 1.15)) * zoom;
    return {
      x: width * .62 + (rx - rz) * scale * .72,
      y: height * .57 + (rx + rz) * scale * .36 - y * scale * 1.15,
      scale,
    };
  }

  function polygon(points, fill, stroke = null, lineWidth = 1) {
    ctx.beginPath();
    points.forEach((point, index) => {
      const p = project(point[0], point[1], point[2]);
      if (index === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y);
    });
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth; ctx.stroke(); }
  }

  function line(points, color, width = 1, dash = []) {
    ctx.beginPath();
    points.forEach((point, index) => {
      const p = project(point[0], point[1], point[2]);
      if (index === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function drawPrism(x, z, width, depth, height, baseY, colors, outline = 'rgba(235,240,241,.78)') {
    const x1 = x - width / 2, x2 = x + width / 2;
    const z1 = z - depth / 2, z2 = z + depth / 2;
    const y1 = baseY, y2 = baseY + height;
    polygon([[x1,y1,z2],[x2,y1,z2],[x2,y2,z2],[x1,y2,z2]], colors.front, outline, .8);
    polygon([[x2,y1,z1],[x2,y1,z2],[x2,y2,z2],[x2,y2,z1]], colors.side, outline, .8);
    polygon([[x1,y2,z1],[x2,y2,z1],[x2,y2,z2],[x1,y2,z2]], colors.top, outline, .8);
  }

  function drawOrientedPrism(car,length,width,height,baseY,colors,outline='rgba(246,250,250,.95)'){
    const forward=car.dir,right=rightOf(forward);
    const corner=(along,across,y)=>[car.x+forward.x*along+right.x*across,y,car.z+forward.z*along+right.z*across];
    const a=corner(-length/2,-width/2,baseY),b=corner(length/2,-width/2,baseY),c=corner(length/2,width/2,baseY),d=corner(-length/2,width/2,baseY);
    const at=corner(-length/2,-width/2,baseY+height),bt=corner(length/2,-width/2,baseY+height),ct=corner(length/2,width/2,baseY+height),dt=corner(-length/2,width/2,baseY+height);
    polygon([a,d,dt,at],colors.front,outline,.8);
    polygon([b,c,ct,bt],colors.side,outline,.8);
    polygon([a,b,bt,at],colors.front,outline,.8);
    polygon([d,c,ct,dt],colors.side,outline,.8);
    polygon([at,bt,ct,dt],colors.top,outline,.8);
  }

  function drawGround() {
    polygon([[-75,-.25,-58],[75,-.25,-58],[75,-.25,58],[-75,-.25,58]], '#111719', '#394346', .85);
    ctx.save();
    ctx.strokeStyle = 'rgba(151,169,173,.15)';
    ctx.lineWidth = .45;
    for (let x = -72; x <= 72; x += 6) line([[x,-.21,-58],[x,-.21,58]], ctx.strokeStyle, .45);
    for (let z = -54; z <= 54; z += 6) line([[-75,-.21,z],[75,-.21,z]], ctx.strokeStyle, .45);
    ctx.restore();
  }

  function drawRoads() {
    for (const z of roadsZ) polygon([[-75,-.12,z-4],[75,-.12,z-4],[75,-.12,z+4],[-75,-.12,z+4]], '#293236', '#687477', .8);
    for (const x of roadsX) polygon([[x-4,-.11,-58],[x+4,-.11,-58],[x+4,-.11,58],[x-4,-.11,58]], '#293236', '#687477', .8);
    ctx.save();
    ctx.shadowBlur = 0;
    for (const z of roadsZ) {
      for (let x = -72; x <= 72; x += 8) {
        if (roadsX.some(rx => Math.abs(rx - x) < 8)) continue;
        line([[x,-.075,z-0.06],[x+3,-.075,z-0.06]], 'rgba(210,219,220,.68)', .85);
      }
      for (const x of roadsX) for (const side of [-1,1]) {
        const curbZ = z + side * 4.65;
        for (let stripe = -3; stripe <= 3; stripe++) {
          line([[x-4.7,-.07,curbZ+stripe*.72],[x-4.05,-.07,curbZ+stripe*.72]], '#bbc4c5', 1.0);
        }
      }
    }
    ctx.restore();
  }

  function drawBuilding(building, index) {
    const { x, z, w, d, h } = building;
    const palette = index % 2
      ? { front: '#657276', side: '#414d51', top: '#aab5b7' }
      : { front: '#788487', side: '#4b585c', top: '#bac3c4' };
    drawPrism(x, z, w, d, h, 0, palette, '#d0d7d8');
    for (let floor = 1; floor < Math.floor(h / 3.6); floor++) {
      const y = floor * 3.6;
      line([[x-w*.36,y,z+d/2+.03],[x+w*.36,y,z+d/2+.03]], '#9aa6a8', .7);
      line([[x+w/2+.03,y,z-d*.34],[x+w/2+.03,y,z+d*.34]], '#758386', .65);
    }
    for (const dx of [-w*.22,w*.22]) {
      line([[x+dx,h+.08,z-d*.28],[x+dx,h+.08,z+d*.28]], '#d4dada', .75);
    }
  }

  function drawTower(time) {
    const x = 58.5, z = -2;
    drawPrism(x,z,3.7,3.7,.68,0,{front:'#202527',side:'#121618',top:'#b9c2c4'});
    const mastX = x;
    line([[x, .68, z],[mastX,19.0,z]], '#e3e8e8', 2.6);
    line([[mastX,19.0,z],[mastX,25.0,z]], '#f4f6f6', 2.0);
    for (const side of [-1,1]) {
      const antennaX = mastX + side * 1.1;
      line([[mastX,19.5,z],[antennaX,19.5,z]], '#cad2d3', 1.4);
      drawPrism(antennaX,z,.18,.62,3.0,19.6,{front:'#d3dcdd',side:'#869395',top:'#f0f2f2'},'#f5f6f6');
      line([[antennaX,19.45,z],[antennaX,23.35,z]], '#f5f6f6', 1.35);
    }
    const tip = project(mastX,25,z);
    ctx.fillStyle='#f2f4f4';ctx.fillRect(tip.x-2,tip.y-2,4,4);
  }

  function drawNode(node, index, time) {
    const p = project(node.x,node.y,node.z);
    const pulse = .82 + .12 * Math.sin(time * .001 + index * 1.7);
    const heightPx = node.roof ? 8 : 7;
    ctx.save();
    ctx.strokeStyle = `rgba(202,213,215,${.65 + pulse*.25})`;
    ctx.lineWidth = 1;
    ctx.shadowColor = '#8fa4a8';ctx.shadowBlur = 1.5;
    ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(p.x,p.y-heightPx*p.scale*.22);ctx.stroke();
    ctx.beginPath();ctx.ellipse(p.x,p.y,2.4*p.scale/5,1.0*p.scale/5,0,0,Math.PI*2);ctx.stroke();
    ctx.fillStyle='#d7dfe0';ctx.fillRect(p.x-1.5,p.y-heightPx*p.scale*.22-1.5,3,3);
    ctx.restore();
  }

  function drawCar(car) {
    const right=rightOf(car.dir);
    const isTarget=car.id===targetCarId;
    const carColors=isTarget?{front:'#126d83',side:'#0e5366',top:'#36c5df'}:{front:'#c1c9ca',side:'#788486',top:'#e1e6e6'};
    drawOrientedPrism(car,4,1.8,.58,.02,carColors,isTarget?'#8cecff':'#edf0f0');
    const cabin={...car,x:car.x-car.dir.x*.32,z:car.z-car.dir.z*.32};
    drawOrientedPrism(cabin,1.9,1.36,.57,.60,isTarget?{front:'#167f96',side:'#0d6577',top:'#86e7f5'}:{front:'#849294',side:'#647275',top:'#c7d0d1'},isTarget?'#bcf5ff':'#eef1f1');
    if(isTarget){const p=project(car.x,.95,car.z);ctx.strokeStyle='#70e4f7';ctx.lineWidth=1;ctx.beginPath();ctx.arc(p.x,p.y,7,0,Math.PI*2);ctx.stroke();}
  }

  function makeNodeLocations() {
    const result = [];
    for (const b of buildings) {
      result.push({x:b.x-b.w*.2,y:b.h+.12,z:b.z,roof:true});
      result.push({x:b.x+b.w*.2,y:b.h+.12,z:b.z,roof:true});
    }
    result.push({x:-60,y:.05,z:-39.3,roof:false},{x:18,y:.05,z:21.3,roof:false},{x:60,y:.05,z:-3.35,roof:false},{x:-27.35,y:.05,z:45,roof:false});
    return result;
  }

  const city = window.createNightCity(document.querySelector('#city-3d'), {buildings, roadsX, roadsZ, nodes});
  const mode = document.querySelector('#camera-mode');
  if (!city) { mode.value='cad'; mode.disabled=true; }
  let press;
  canvas.addEventListener('pointerdown', e => {press=[e.clientX,e.clientY];});
  canvas.addEventListener('pointerup', e => {
    if (!city || mode.value==='cad' || !press || acquisition.active || Math.hypot(e.clientX-press[0],e.clientY-press[1])>5) return;
    const id=city.pick(e.clientX,e.clientY);
    if(id!=null){targetCarId=id; syncTargetOptions(); mode.value='follow';}
  });
  let ping = null;
  const showPings = document.querySelector('#show-pings');
  function pingPosition(time) {
    if (!ping || !acquisition.active || acquisition.paused || !showPings.checked ||
        ping.target !== String(targetCarId)) return null;
    const progress = (time - ping.start) / ping.duration;
    if (progress < 0 || progress >= 1) return null;
    let distance = progress * ping.length;
    for (let i = 0; i < ping.lengths.length; ++i) {
      const segment = ping.lengths[i];
      if (segment > 0 && distance <= segment) {
        const a = ping.points[i], b = ping.points[i + 1];
        return a.map((value, axis) => value + (b[axis] - value) * distance / segment);
      }
      distance -= segment;
    }
    return null;
  }
  function receivePing(route) {
    ping = null;
    if (!route || !acquisition.active || acquisition.paused || !showPings.checked) return;
    const points = route.points;
    const lengths = points.slice(1).map((b,i)=>Math.hypot(...b.map((v,k)=>v-points[i][k])));
    ping = {...route, lengths, length:lengths.reduce((a,b)=>a+b,0), start:performance.now(),
           duration:Math.min(750, acquisition.interval*850)};
  }
  function draw(time, isInitial = false) {
    if (city && mode.value!=='cad' && city.draw({ping:pingPosition(time),cars,targetCarId,nodeCount,yaw,zoom,mode:mode.value,time})) {
      canvas.style.opacity='0';
      document.querySelector('#gpu-label').textContent='WEBGL · NIGHT DISTRICT';
      return;
    }
    canvas.style.opacity='1';
    document.querySelector('#gpu-label').textContent='CANVAS · CAD OVERVIEW';
    const width = canvas.clientWidth, height = canvas.clientHeight;
    ctx.fillStyle = '#111719';ctx.fillRect(0,0,width,height);
    drawGround();
    drawRoads();
    const orderedBuildings = [...buildings].sort((a,b) => (a.x+a.z)-(b.x+b.z));
    orderedBuildings.forEach((building,index) => drawBuilding(building,index));
    drawTower(time);
    nodes.slice(0,nodeCount).forEach((node,index) => drawNode(node,index,time));
    cars.forEach(drawCar);
    const point = pingPosition(time);
    if (point) {
      const p = project(...point);
      ctx.save(); ctx.fillStyle='#dfffff'; ctx.shadowColor='#43d8ff'; ctx.shadowBlur=10;
      ctx.beginPath(); ctx.arc(p.x,p.y,3,0,2*Math.PI); ctx.fill(); ctx.restore();
    }
    if (isInitial && loading) loading.classList.add('hidden');
  }

  function syncTargetOptions() {
    const live = cars.map(car => car.id);
    if(!live.includes(targetCarId))targetCarId=live[0]??null;
    const signature=live.join(',');
    if(targetSelect.dataset.ids!==signature){
      targetSelect.dataset.ids=signature;
      targetSelect.replaceChildren(...cars.map(car=>{const option=document.createElement('option');option.value=String(car.id);option.textContent=`Vehicle ${String(car.id+1).padStart(2,'0')}`;return option;}));
    }
    if(targetCarId!==null)targetSelect.value=String(targetCarId);
  }

  function sendAcquisitionFrame() {
    const socket=acquisition.socket;
    if(!acquisition.active||acquisition.paused||acquisition.waitingFrame||!socket||socket.readyState!==WebSocket.OPEN)return;
    const now=performance.now()/1000;
    if(now-acquisition.lastFrameAt<acquisition.interval)return;
    acquisition.lastFrameAt=now;
    const target=cars.find(car=>car.id===targetCarId);
    if(!target)return;
    acquisition.waitingFrame=true;
    socket.send(JSON.stringify({type:'scene_frame',schema_version:'semantic-twin-scene/1.0',timestamp_sim_s:elapsed,scene:{id:'urban-test-block-a',buildings:buildings.map((b,i)=>({id:`building-${i+1}`,x:b.x,y:0,z:b.z,width:b.w,depth:b.d,height:b.h})),roads_x:roadsX,roads_z:roadsZ},radio_nodes:nodes.slice(0,nodeCount).map((n,i)=>({id:`node-${String(i+1).padStart(2,'0')}`,x:n.x,y:n.y,z:n.z,role:n.roof?'rooftop':'street'})),target_vehicle:{id:String(target.id),x:target.x,y:.72,z:target.z,vx:target.dir.x*target.velocity,vy:0,vz:target.dir.z*target.velocity,heading_rad:Math.atan2(target.dir.z,target.dir.x),phase:target.phase},vehicles:cars.map(car=>({id:String(car.id),x:car.x,y:.29,z:car.z,vx:car.dir.x*car.velocity,vy:0,vz:car.dir.z*car.velocity,heading_rad:Math.atan2(car.dir.z,car.dir.x),phase:car.phase})),traffic:{active_count:cars.length,target_count:targetCars}}));
  }

  function setAcquisitionState(label, online=false){acqStatus.lastChild.textContent=` ${label}`;acqStatus.classList.toggle('is-online',online);}
  function connectAcquisition(){
    if(acquisition.socket&&[WebSocket.OPEN,WebSocket.CONNECTING].includes(acquisition.socket.readyState))return;
    try{
      const socket=new WebSocket('ws://127.0.0.1:8796');acquisition.socket=socket;
      socket.addEventListener('open',()=>{acqStart.disabled=false;setAcquisitionState('READY',true);acqProgress.textContent='Sionna RT 2.2.0 service connected. Ready to capture.';});
      socket.addEventListener('message',event=>{let message;try{message=JSON.parse(event.data)}catch{return}
        if(message.type==='hello' && message.cpu_fallback) document.querySelector('#workspace-status').textContent='Capture uses CPU ray tracing because GPU initialization failed.';
        if(message.type==='status'){if(message.frame_done){acquisition.waitingFrame=false;receivePing(message.ping);window.dispatchEvent(new CustomEvent("rt-frame",{detail:message}));}if(message.status==='complete'){acquisition.active=false;acquisition.paused=false;acquisition.waitingFrame=false;targetSelect.disabled=false;acqStart.disabled=false;acqPause.disabled=true;acqStop.disabled=true;setAcquisitionState('COMPLETE',true);acqProgress.textContent=`Capture complete · ${message.frames} frames · ${message.paths} paths`;acqOutput.hidden=false;acqOutput.textContent=`Saved ${profiles[batchIndex]} · ${message.frames} frames`;
          window.dispatchEvent(new Event('capture-saved'));
          if(batchRunning && message.frames>0 && ++batchIndex<profiles.length){acqStart.click();}
          else {batchIndex=0;batchRunning=false;}}else{acqProgress.textContent=message.message ? profiles[batchIndex]+' · '+message.message : `${message.frames||0} frames · ${message.paths||0} paths`;}}
        if(message.type==='error'){batchRunning=false;batchIndex=0;acqProgress.textContent=`Sionna error: ${message.message}`;setAcquisitionState('ERROR');acquisition.active=false;acquisition.waitingFrame=false;targetSelect.disabled=false;acqStart.disabled=false;acqPause.disabled=true;acqStop.disabled=true;}
      });
      socket.addEventListener('close',()=>{
        if(acquisition.socket!==socket)return;
        const interrupted=acquisition.active; batchRunning=false;batchIndex=0;
        acquisition.socket=null; acquisition.active=false; acquisition.paused=false;
        acquisition.waitingFrame=false; ping=null; targetSelect.disabled=false;
        acqStart.disabled=false; acqPause.disabled=true; acqStop.disabled=true;
        acqPause.textContent='Pause';
        setAcquisitionState('OFFLINE');
        acqProgress.textContent=managedTwin
          ? (interrupted?'Capture interrupted. ':'')+'Click Start capture to reconnect.'
          : 'Open the 3D edition using Open Digital Twin.cmd to start RT automatically.';
      });
      socket.addEventListener('error',()=>{setAcquisitionState('OFFLINE');acqProgress.textContent='Start the Sionna RT service, then retry.';});
    }catch{setAcquisitionState('OFFLINE');}
  }

  targetSelect.addEventListener('change',()=>{targetCarId=Number(targetSelect.value);});
  acqStart.addEventListener('click',async ()=>{
    acqStart.disabled=true;
    acqProgress.textContent='Starting the capture service…';
    try { await startTwinService('capture'); }
    catch(error){acqStart.disabled=false;acqProgress.textContent=error.message;return;}
    connectAcquisition();const socket=acquisition.socket;
    const begin=()=>{batchRunning=true;const profile=profiles[batchIndex];const preset={balanced:{nodes:4,cars:10},sparse:{nodes:3,cars:5},dense:{nodes:8,cars:15}}[profile];slider.value=String(preset.nodes);slider.dispatchEvent(new Event('input'));carSlider.value=String(preset.cars);carSlider.dispatchEvent(new Event('input'));targetCarId=cars[0]?.id??targetCarId;targetSelect.value=String(targetCarId);acquisition.duration=200;acquisition.interval=Number(document.querySelector('#acq-interval').value);acquisition.active=true;acquisition.paused=false;acquisition.startedAt=performance.now()/1000;acquisition.lastFrameAt=-Infinity;acquisition.waitingFrame=false;acqOutput.hidden=true;targetSelect.disabled=true;acqStart.disabled=true;acqPause.disabled=false;acqStop.disabled=false;setAcquisitionState('CAPTURING',true);acqProgress.textContent='Synchronizing live scene and starting PathSolver…';socket.send(JSON.stringify({type:'start',duration_s:acquisition.duration,sample_interval_s:acquisition.interval,radio_target_id:String(targetCarId),frequency_hz:28000000000,max_depth:3,scenario_id:`${profile}-${Date.now()}-${Math.floor(Math.random()*1e9)}`,scenario_profile:profile,scenario_parameters:{radio_node_count:preset.nodes,target_vehicle_count:preset.cars,building_count:buildings.length}}));};
    if(socket?.readyState===WebSocket.OPEN)begin();
    else if(socket?.readyState===WebSocket.CONNECTING){
      socket.addEventListener('open',begin,{once:true});
      socket.addEventListener('close',()=>{acqStart.disabled=false;},{once:true});
    }else{acqStart.disabled=false;acqProgress.textContent='Connection failed. Retry capture.';}
  });
  acqPause.addEventListener('click',()=>{if(!acquisition.socket||!acquisition.active)return;acquisition.paused=!acquisition.paused;acqPause.textContent=acquisition.paused?'Resume':'Pause';setAcquisitionState(acquisition.paused?'PAUSED':'CAPTURING',true);acquisition.socket.send(JSON.stringify({type:acquisition.paused?'pause':'resume'}));});
  acqStop.addEventListener('click',()=>{batchRunning=false;acquisition.socket?.send(JSON.stringify({type:'stop'}));acquisition.active=false;targetSelect.disabled=false;acqStart.disabled=false;acqPause.disabled=true;acqStop.disabled=true;acqStart.disabled=true;setAcquisitionState('SAVING',true);acqProgress.textContent='Finalizing the current dataset partition…';});

  function drawDust(time) {
    ctx.save();
    for (let i=0;i<55;i++) {
      const x = ((i*137 + Math.sin(time*.0004+i)*19) % 997)/997;
      const y = ((i*71 + Math.cos(time*.0003+i)*13) % 521)/521;
      const px = canvas.clientWidth*(.30 + x*.67);
      const py = canvas.clientHeight*(.08 + y*.75);
      ctx.globalAlpha = .12 + ((i%4)*.045);
      ctx.fillStyle = '#eaf0f1';ctx.fillRect(px,py,1,1);
    }
    ctx.restore();
  }

  let spawnTimer = 0;
  function animate(now) {
    const dt = Math.min(.05, Math.max(0,(now-previousTime)/1000));
    previousTime = now;
    elapsed += dt;
    if (autoRotate && !isDragging) yaw += dt * .035;
    for (let i=cars.length-1;i>=0;i--) {
      const car=cars[i];
      car.age+=dt;
      if(car.phase==='junctionWait'){
        car.wait=Math.max(0,car.wait-dt);
        if(car.wait===0){
          const owner=junctionLocks.get(car.junction);
          if(owner===undefined||owner===car.id){junctionLocks.set(car.junction,car.id);startTurn(car,randomTurn(car));}
        }
      } else if(car.phase==='edgeWait'){
        car.wait=Math.max(0,30-car.age);
        if(car.wait===0)car.phase='exit';
      } else {
        let desired=car.phase==='exit'?car.baseSpeed:car.baseSpeed*(car.phase==='curve'?.82:1);
        if(car.phase==='line'){
          for(const leader of cars){
            if(leader===car||leader.roadKey!==car.roadKey||!['line','junctionWait','edgeWait'].includes(leader.phase))continue;
            const alignment=leader.dir.x*car.dir.x+leader.dir.z*car.dir.z;
            if(alignment<.88)continue;
            const gap=(leader.x-car.x)*car.dir.x+(leader.z-car.z)*car.dir.z;
            if(gap>0&&gap<10)desired=Math.min(desired,Math.max(0,(gap-4.8)*1.6));
          }
        }
        const response=desired<car.velocity?7.5:3.4;
        car.velocity+=(desired-car.velocity)*Math.min(1,response*dt);
        const travel=car.velocity*dt;
        if(car.phase==='line'){
          car.segment.progress=Math.min(car.segment.length,car.segment.progress+travel);
          const t=car.segment.length?car.segment.progress/car.segment.length:1;
          car.x=car.segment.from.x+(car.segment.to.x-car.segment.from.x)*t;
          car.z=car.segment.from.z+(car.segment.to.z-car.segment.from.z)*t;
          if(t>=1){
            if(car.segment.kind==='junction'){car.phase='junctionWait';car.wait=.28+random()*1.3;}
            else {car.phase='edgeWait';car.wait=Math.max(0,30-car.age);}
          }
        } else if(car.phase==='curve'){
          car.segment.progress=Math.min(car.segment.length,car.segment.progress+travel);
          const t=car.segment.length?car.segment.progress/car.segment.length:1;
          const point=cubicPoint(car.segment,t);
          car.x=point.x;car.z=point.z;
          const ahead=cubicPoint(car.segment,Math.min(1,t+.012));
          const dx=ahead.x-point.x,dz=ahead.z-point.z,norm=Math.hypot(dx,dz)||1;
          car.dir={x:dx/norm,z:dz/norm};
          if(t>=1)finishCurve(car);
        } else if(car.phase==='exit'){
          car.x+=car.dir.x*travel;car.z+=car.dir.z*travel;
          if(Math.abs(car.x)>82||Math.abs(car.z)>65)cars.splice(i,1);
        }
      }
    }
    spawnTimer -= dt;
    if (cars.length < targetCars && spawnTimer<=0) {
      const candidates=entries.filter(entry=>cars.every(car=>car.entry!==entry.entry||Math.hypot(car.x-entry.x,car.z-entry.z)>11));
      if(candidates.length)addCar(candidates[Math.floor(random()*candidates.length)]);
      spawnTimer=.65;
    }
    if(now-lastUiUpdate>250){
      lastUiUpdate=now;carCountValue.textContent=String(cars.length);carTargetValue.textContent=String(targetCars);meter.style.width=`${Math.min(100,cars.length*6.7)}%`;syncTargetOptions();
    }
    sendAcquisitionFrame();
    draw(now);
    requestAnimationFrame(animate);
  }

  slider.addEventListener('input',()=>{nodeCount=Number(slider.value);nodeValue.textContent=String(nodeCount);nodeCaption.textContent=`${nodeCount} ${nodeCount===1?'node':'nodes'} distributed`;});
  carSlider.addEventListener('input',()=>{targetCars=Number(carSlider.value);carTargetValue.textContent=String(targetCars);});
  homeButton.addEventListener('click',()=>{yaw=-.16;zoom=1;});
  rotateButton.addEventListener('click',()=>{autoRotate=!autoRotate;rotateButton.classList.toggle('is-active',autoRotate);rotateButton.setAttribute('aria-label',autoRotate?'Pause automatic rotation':'Start automatic rotation');rotateButton.title=autoRotate?'Pause automatic rotation':'Start automatic rotation';});
  canvas.addEventListener('pointerdown',event=>{isDragging=true;lastPointer={x:event.clientX,y:event.clientY};canvas.setPointerCapture(event.pointerId);});
  canvas.addEventListener('pointermove',event=>{if(!isDragging||!lastPointer)return;yaw+=(event.clientX-lastPointer.x)*.004;lastPointer={x:event.clientX,y:event.clientY};});
  const stopDrag=event=>{isDragging=false;lastPointer=null;if(canvas.hasPointerCapture(event.pointerId))canvas.releasePointerCapture(event.pointerId);};
  canvas.addEventListener('pointerup',stopDrag);canvas.addEventListener('pointercancel',stopDrag);
  canvas.addEventListener('wheel',event=>{event.preventDefault();zoom=Math.min(1.5,Math.max(.65,zoom-event.deltaY*.00065));},{passive:false});
  window.addEventListener('resize',resize,{passive:true});
  resize();
  if(publicDemo){
    const capturePanel = document.querySelector('.acquisition-section');
    capturePanel.previousElementSibling.hidden = true;
    capturePanel.hidden = true;
    document.querySelector('#workspace-status').textContent = 'Public demo · Live capture and inference run in the local workspace.';
  }else if(managedTwin){
    setAcquisitionState('STARTING');
    acqProgress.textContent='Starting Sionna RT and checking the ray-tracing backend…';
    acqStart.disabled=true;
    startTwinService('capture').then(connectAcquisition).catch(error=>{
      setAcquisitionState('OFFLINE');
      acqProgress.textContent=error.message+' · Click Start capture to retry.';
      acqStart.disabled=false;
    });
  }else{
    connectAcquisition();
  }
  requestAnimationFrame(animate);
})();
