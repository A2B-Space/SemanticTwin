// A single instanced mesh draws the district and its traffic. Coordinates are metres.
window.createNightCity = function(canvas, scene) {
  const gl = canvas.getContext('webgl2', {alpha:false, antialias:true});
  if (!gl) return null;
  const vertex = `#version 300 es
  in vec3 corner, normal, center, size, tint;
  in float heading;
  uniform vec3 eye, rightAxis, upAxis, forwardAxis;
  uniform vec2 lens;
  out vec3 color;
  void main(){
    float c=cos(heading), s=sin(heading);
    mat3 rot=mat3(c,0,s, 0,1,0, -s,0,c);
    vec3 relative=center+rot*(corner*size)-eye;
    float depth=dot(relative,forwardAxis);
    gl_Position=vec4(dot(relative,rightAxis)*lens.x,dot(relative,upAxis)*lens.y,1.002*depth-.4,depth);
    float light=.50+.50*max(0.,dot(rot*normal,normalize(vec3(-.45,1.,.64))));
    color=mix(tint*light, vec3(.061,.076,.094),smoothstep(85.,260.,depth)*.83);
  }`;
  const fragment = `#version 300 es
  precision mediump float; in vec3 color; out vec4 pixel;
  void main(){pixel=vec4(color,1.);}`;
  const program=gl.createProgram();
  for(const [type,source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]){
    const shader=gl.createShader(type); gl.shaderSource(shader,source); gl.compileShader(shader);
    gl.attachShader(program,shader);
  }
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS)) return null;
  gl.useProgram(program);
  const uniforms=Object.fromEntries(['eye','rightAxis','upAxis','forwardAxis','lens'].map(k=>[k,gl.getUniformLocation(program,k)]));
  const vertices=[];
  for(let axis=0;axis<3;axis++) for(const sign of [-1,1]){
    for(const [u,v] of [[-1,-1],[1,-1],[1,1],[-1,-1],[1,1],[-1,1]]){
      const pos=[0,0,0],n=[0,0,0]; pos[axis]=sign*.5;n[axis]=sign;
      pos[(axis+1)%3]=u*.5;pos[(axis+2)%3]=v*.5;vertices.push(...pos,...n);
    }
  }
  function attribute(name,count,stride,offset,divisor){
    const i=gl.getAttribLocation(program,name);gl.enableVertexAttribArray(i);
    gl.vertexAttribPointer(i,count,gl.FLOAT,false,stride*4,offset*4);gl.vertexAttribDivisor(i,divisor);
  }
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(vertices),gl.STATIC_DRAW);
  attribute('corner',3,6,0,0);attribute('normal',3,6,3,0);
  const fixed=[];
  function box(x,y,z,w,h,d,color,angle=0){fixed.push(x,y,z,w,h,d,...color,angle);}
  const asphalt=[.15,.17,.19],line=[.70,.74,.75],metal=[.55,.60,.64];
  box(0,-.65,0,164,1,128,[.20,.23,.24]);
  for(const x of scene.roadsX){
    box(x,-.08,0,8,.1,128,asphalt);
    for(let z=-62;z<64;z+=5)if(scene.roadsZ.every(r=>Math.abs(r-z)>5))box(x,.04,z,.16,.05,2,line);
  }
  for(const z of scene.roadsZ){
    box(0,-.06,z,164,.1,8,asphalt);
    for(let x=-79;x<82;x+=5)if(scene.roadsX.every(r=>Math.abs(r-x)>5))box(x,.04,z,2,.05,.16,line);
  }
  scene.buildings.forEach(({x,z,w,d,h},i)=>{
    box(x,.12,z,w+2,.24,d+1,[.40,.43,.44]);
    box(x,h/2,z,w,h,d,[.26+i*.024,.29+i*.022,.32+i*.02]);
    box(x,h,z,w+.28,.35,d+.28,metal);
    box(x,h+.62,z,w*.44,1.1,d*.40,[.28,.32,.34]);
    for(let y=1.6;y<h-.4;y+=2.6){
      for(let a=-w/2+1;a<w/2-.4;a+=1.7)for(const sign of [-1,1])
        box(x+a,y,z+sign*d/2,1.05,1.05,.08,Math.cos(a+y+i)>-.25?[.85,.84,.73]:[.31,.40,.45]);
      for(let a=-d/2+1;a<d/2-.4;a+=1.7)for(const sign of [-1,1])
        box(x+sign*w/2,y,z+a,.08,1.05,1,Math.sin(a+y+i)>.1?line:[.29,.38,.42]);
    }
  });
  box(58.5,.3,-2,3.7,.6,3.7,metal);box(58.5,12.5,-2,.34,25,.34,line);
  for(const s of [-1,1])box(58.5+s*.65,19,-2,.4,3,.4,metal);
  const staticCount=fixed.length/10;
  function buffer(data,usage){
    const result=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,result);gl.bufferData(gl.ARRAY_BUFFER,data,usage);return result;
  }
  const staticBuffer=buffer(new Float32Array(fixed),gl.STATIC_DRAW);
  const dynamicBuffer=buffer(32768,gl.DYNAMIC_DRAW);
  function instances(buf,count){
    gl.bindBuffer(gl.ARRAY_BUFFER,buf);
    attribute('center',3,10,0,1);attribute('size',3,10,3,1);
    attribute('tint',3,10,6,1);attribute('heading',1,10,9,1);
    gl.drawArraysInstanced(gl.TRIANGLES,0,36,count);
  }
  const unit=v=>{const len=Math.hypot(...v)||1;return v.map(x=>x/len);};
  const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const dot=(a,b)=>a.reduce((sum,v,i)=>sum+v*b[i],0);
  let camera, lastMode, picks=[];
  return {
    screenPosition(id){return picks.find(p=>p.id===id);},
    pick(x,y){return picks.filter(p=>Math.hypot(p.x-x,p.y-y)<p.radius).sort((a,b)=>a.depth-b.depth)[0]?.id;},
    draw({ping,cars,targetCarId,nodeCount,yaw,zoom,mode,time,links=[]}){
      if(gl.isContextLost())return false;
      const rect=canvas.getBoundingClientRect();if(!rect.width||!rect.height)return false;
      const ratio=Math.min(devicePixelRatio||1,1.5);
      const w=Math.round(rect.width*ratio),h=Math.round(rect.height*ratio);
      if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
      const car=cars.find(c=>c.id===targetCarId),follow=mode==='follow'&&car;
      const focus=follow?[car.x,1,car.z]:[0,2,0];
      const angle=follow?Math.atan2(-car.dir.z,-car.dir.x)+yaw+.16:yaw+.95;
      const distance=(follow?12:105*Math.max(1,1.45*h/w))/zoom;
      const desired=[focus[0]+distance*Math.cos(angle),focus[1]+distance*(follow?.48:.77),focus[2]+distance*Math.sin(angle)];
      camera=lastMode===mode?camera.map((x,i)=>x+(desired[i]-x)*.13):desired;lastMode=mode;
      const forward=unit(focus.map((v,i)=>v-camera[i])),right=unit(cross(forward,[0,1,0])),up=cross(right,forward);
      for(const [k,v] of Object.entries({eye:camera,rightAxis:right,upAxis:up,forwardAxis:forward}))gl.uniform3fv(uniforms[k],v);
      gl.uniform2f(uniforms.lens,1.83*h/w,1.83);gl.viewport(0,0,w,h);
      gl.clearColor(.055,.068,.084,1);gl.enable(gl.DEPTH_TEST);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
      instances(staticBuffer,staticCount);fixed.length=0;
      for(const n of scene.nodes.slice(0,nodeCount)){
        box(n.x,n.y+1,n.z,.16,2,.16,metal);box(n.x,n.y+2,n.z,.45,.45,.45,[.87,.98,1]);
      }
      if(ping){
        const depth=dot(ping.map((v,i)=>v-camera[i]),forward);
        const size=Math.max(.22,depth*5/Math.max(1,rect.height));
        box(...ping,size,size,size,[.50,1.35,1.65]);
      }
      for(const {from,to,color} of links){
        const steps=Math.max(6,Math.ceil(Math.hypot(...to.map((v,i)=>v-from[i]))/2));
        for(let step=1;step<steps;step++){
          const point=from.map((v,i)=>v+(to[i]-v)*step/steps);
          box(...point,.22,.22,.22,color);
        }
      }
      picks=[];
      for(const c of cars){
        const a=Math.atan2(c.dir.z,c.dir.x),selected=c.id===targetCarId;
        function part(dx,y,dz,w,h,d,color){box(c.x+dx*Math.cos(a)-dz*Math.sin(a),y,c.z+dx*Math.sin(a)+dz*Math.cos(a),w,h,d,color,a);}
        if(c.ambulance){
          const accent=c.priority?[1,.50,.19]:[.22,.81,.91];
          part(0,.65,0,4.4,.85,1.84,[.91,.93,.91]);
          part(-.58,1.38,0,3.0,.9,1.83,[.91,.93,.91]);
          part(1.38,1.11,0,1.04,.48,1.68,[.22,.32,.39]);
          for(const side of [-1,1])part(-.58,1.05,side*.925,2.98,.17,.022,accent);
          part(-.47,1.85,0,.76,.06,.18,accent);
          part(-.47,1.85,0,.18,.06,.70,accent);
          part(.35,1.87,0,.18,.10,1.18,accent);
        }else{
          part(0,.58,0,3.35,.68,1.54,selected?[.04,.68,1]:metal);
          part(-.2,1.10,0,1.70,.54,1.28,[.21,.30,.35]);
        }
        for(const side of [-1,1]){
          part(1.65,.64,side*.50,.12,.20,.33,[1,.99,.84]);
          part(-1.65,.61,side*.52,.10,.16,.30,[.83,.22,.16]);
          for(const end of [-1,1])part(end*1.05,.34,side*.73,.58,.53,.18,[.075,.082,.09]);
        }
        const delta=[c.x-camera[0],.8-camera[1],c.z-camera[2]],depth=dot(delta,forward);
        if(depth>.2)picks.push({id:c.id,depth,x:rect.left+rect.width/2+dot(delta,right)*rect.height*.915/depth,
          y:rect.top+rect.height/2-dot(delta,up)*rect.height*.915/depth,radius:Math.max(6,rect.height*1.7/depth)});
      }
      gl.bindBuffer(gl.ARRAY_BUFFER,dynamicBuffer);gl.bufferSubData(gl.ARRAY_BUFFER,0,new Float32Array(fixed));instances(dynamicBuffer,fixed.length/10);
      return true;
    }
  };
};
