const modelApi = 'http://127.0.0.1:8797/api/';
async function modelAction(route, payload = {}) {
  const response = await fetch(modelApi + route, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Request failed');
  return data;
}
function element(tag,text) {
  const node=document.createElement(tag);
  node.textContent=text;
  return node;
}
function bar(holder,label,fraction,value) {
  const row=element('div',''); row.className='forecast-row';
  const track=element('span','');track.className='forecast-track';
  const fill=element('i','');fill.style.width=(100*Math.max(0,Math.min(1,fraction)))+'%';
  track.append(fill);row.append(element('span',label),track,element('span',value));holder.append(row);
}
function ranking(holder,result) {
  holder.replaceChildren(element('p','Frame '+result.frame+(result.target?' · Target '+result.target:'')));
  const best=result.ranking[0].score,low=result.ranking.at(-1).score;
  for(const [i,r] of result.ranking.entries()) bar(holder,(i+1)+'. Node '+r.node+' / beam '+r.beam,(r.score-low)/(best-low||1),r.score.toFixed(3));
}
for(const card of document.querySelectorAll('[data-model-actions]')){
  const output=card.querySelector('[role=status]');
  for(const btn of card.querySelectorAll('[data-route]')){
    btn.onclick=async()=>{
      btn.disabled=true;output.textContent='Working…';
      try{
        const route=btn.dataset.route;
        const result=await modelAction(route,{index:Number(card.querySelector('input[type=number]')?.value||0)});
        output.replaceChildren();
        if(result.ranking){
          ranking(output,result);
          const map=document.querySelector('#mlp2-score-heatmap');
          if(map && result.scores){
            map.replaceChildren();
            const values=result.scores.flat(),lo=Math.min(...values),hi=Math.max(...values);
            result.scores.forEach((row,i)=>{
              map.append(element('p','Node '+result.nodes[i]+' · beams 0–'+(row.length-1)));
              const strip=element('div','');strip.className='beam-strip';
              row.forEach((v,b)=>{const tile=element('i','');tile.style.opacity=.12+.88*(v-lo)/(hi-lo||1);tile.title='Beam '+b+' · '+v.toFixed(3);strip.append(tile);});map.append(strip);
            });
          }
        }else if(result.survival){
          output.append(element('p',result.node+' · frame '+result.frame+' · survival probability and predicted path quality'));
          result.horizons.forEach((h,i)=>bar(output,'+'+h+' observations',result.survival[i],(100*result.survival[i]).toFixed(1)+'% · '+result.quality[i].toFixed(2)+' dB'));
        }else if(result.twin){
          for(const [title,data] of [['Digital Twin held-out replay',result.twin],['DeepSense Unit 3 · archived reference',result.deepsense]]){
            output.append(element('h4',title+' · '+data[0].observations+' decisions'));
            for(const r of data)bar(output,r.policy,Number(r.top3_pct)/100,Number(r.top3_pct).toFixed(1)+'% Top-3 · '+Number(r.transmission_rate_pct).toFixed(1)+'% sent · '+Number(r.mean_aoi_s).toFixed(2)+' s age');
          }
        }else output.textContent='Deployed MLP-1 and MLP-2. Live ranking is ready in the Digital Twin.';
      }catch(error){output.textContent=error.message;}finally{btn.disabled=false;}
    };
  }
}
let liveBusy=false;
window.addEventListener('rt-frame',async({detail})=>{
  if(liveBusy||!document.querySelector('#live-ranking')?.checked)return;
  liveBusy=true;
  const output=document.querySelector('#live-result');
  try{
    const result=await modelAction('mlp2/live',{run:detail.run_id,frame:detail.decision_frame});
    if(result.ranking)ranking(output,result);else output.textContent=result.message;
  }catch(error){output.textContent=error.message;}finally{liveBusy=false;}
});
