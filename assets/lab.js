/* ============================================================
   线性代数详解 · 共享交互引擎
   每个 widget 都用 if(!el)return 守卫，可安全在任意页面加载。
   ============================================================ */

/* ---------- 通用工具 ---------- */
function gcd(a,b){a=Math.abs(a);b=Math.abs(b);while(b){[a,b]=[b,a%b];}return a||1;}
function toFrac(x){
  if(!isFinite(x))return '∞';
  if(Math.abs(x)<1e-9)return '0';
  if(Math.abs(x-Math.round(x))<1e-9)return String(Math.round(x));
  for(let q=2;q<=24;q++){const p=x*q;if(Math.abs(p-Math.round(p))<1e-6){let pp=Math.round(p);const g=gcd(Math.abs(pp),q);return (pp/g)+'/'+(q/g);}}
  return x.toFixed(2);
}
function fmt(x){return Math.abs(x-Math.round(x))<1e-9?String(Math.round(x)):x.toFixed(2);}

/* ---------- 线性代数辅助 ---------- */
function matVec(A,x){return A.map(r=>r.reduce((s,a,j)=>s+a*x[j],0));}
function transpose(A){return A[0].map((_,j)=>A.map(r=>r[j]));}
function matMul(A,B){const Bt=transpose(B);return A.map(r=>Bt.map(c=>r.reduce((s,a,k)=>s+a*c[k],0)));}
function eig2x2(A){
  const a=A[0][0],b=A[0][1],c=A[1][0],d=A[1][1];
  const tr=a+d,det=a*d-b*c,disc=tr*tr-4*det;
  if(disc<-1e-9)return{real:false};
  const s=Math.sqrt(Math.max(0,disc)),l1=(tr+s)/2,l2=(tr-s)/2;
  function vec(l){let v=Math.abs(b)>1e-9?[b,l-a]:(Math.abs(c)>1e-9?[l-d,c]:[1,0]);
    const n=Math.hypot(v[0],v[1])||1;return[v[0]/n,v[1]/n];}
  return{real:true,vals:[l1,l2],vecs:[vec(l1),vec(l2)]};
}
/* 对称矩阵 Jacobi 特征分解：返回升序特征值与对应特征向量(列) */
function jacobiEigen(Ain,iters=120){
  const n=Ain.length;let A=Ain.map(r=>r.slice());
  let V=[];for(let i=0;i<n;i++){V.push(Array(n).fill(0));V[i][i]=1;}
  for(let s=0;s<iters;s++){
    let p=0,q=1,mx=0;
    for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)if(Math.abs(A[i][j])>mx){mx=Math.abs(A[i][j]);p=i;q=j;}
    if(mx<1e-11)break;
    const app=A[p][p],aqq=A[q][q],apq=A[p][q];
    const phi=0.5*Math.atan2(2*apq,app-aqq),c=Math.cos(phi),sn=Math.sin(phi);
    for(let i=0;i<n;i++){const aip=A[i][p],aiq=A[i][q];A[i][p]=c*aip-sn*aiq;A[i][q]=sn*aip+c*aiq;}
    for(let i=0;i<n;i++){const api=A[p][i],aqi=A[q][i];A[p][i]=c*api-sn*aqi;A[q][i]=sn*api+c*aqi;}
    for(let i=0;i<n;i++){const vip=V[i][p],viq=V[i][q];V[i][p]=c*vip-sn*viq;V[i][q]=sn*vip+c*viq;}
  }
  const vals=A.map((r,i)=>r[i]),idx=vals.map((_,i)=>i).sort((a,b)=>vals[a]-vals[b]);
  return{values:idx.map(i=>vals[i]),vectors:idx.map(i=>V.map(row=>row[i]))};
}

/* ---------- 2D 平面绘图器 ---------- */
function makePlane(canvas,opt={}){
  const o=Object.assign({xmin:-5,xmax:5,ymin:-4,ymax:4},opt);
  const ctx=canvas.getContext('2d'),W=canvas.width,H=canvas.height;
  const accent=getComputedStyle(document.documentElement).getPropertyValue('--c').trim()||'#4f46e5';
  const sx=x=>(x-o.xmin)/(o.xmax-o.xmin)*W, sy=y=>H-(y-o.ymin)/(o.ymax-o.ymin)*H;
  function mouseWorld(ev){
    const r=canvas.getBoundingClientRect();
    const cx=ev.touches?ev.touches[0].clientX:ev.clientX, cy=ev.touches?ev.touches[0].clientY:ev.clientY;
    const px=(cx-r.left)/r.width*W, py=(cy-r.top)/r.height*H;
    return[o.xmin+px/W*(o.xmax-o.xmin),o.ymin+(H-py)/H*(o.ymax-o.ymin)];
  }
  const P={ctx,W,H,sx,sy,o,accent,mouseWorld};
  P.clear=function(){ctx.clearRect(0,0,W,H);ctx.fillStyle='#fff';ctx.fillRect(0,0,W,H);};
  P.grid=function(){
    ctx.lineWidth=1;ctx.strokeStyle='#eef0f6';
    for(let x=Math.ceil(o.xmin);x<=o.xmax;x++){ctx.beginPath();ctx.moveTo(sx(x),0);ctx.lineTo(sx(x),H);ctx.stroke();}
    for(let y=Math.ceil(o.ymin);y<=o.ymax;y++){ctx.beginPath();ctx.moveTo(0,sy(y));ctx.lineTo(W,sy(y));ctx.stroke();}
    ctx.strokeStyle='#c5c8d6';ctx.lineWidth=1.6;
    ctx.beginPath();ctx.moveTo(0,sy(0));ctx.lineTo(W,sy(0));ctx.stroke();
    ctx.beginPath();ctx.moveTo(sx(0),0);ctx.lineTo(sx(0),H);ctx.stroke();
  };
  P.skewgrid=function(b1,b2,color,n=6){
    ctx.save();ctx.strokeStyle=color;ctx.globalAlpha=.28;ctx.lineWidth=1.2;
    for(let i=-n;i<=n;i++){
      ctx.beginPath();ctx.moveTo(sx(i*b1[0]-n*b2[0]),sy(i*b1[1]-n*b2[1]));ctx.lineTo(sx(i*b1[0]+n*b2[0]),sy(i*b1[1]+n*b2[1]));ctx.stroke();
      ctx.beginPath();ctx.moveTo(sx(-n*b1[0]+i*b2[0]),sy(-n*b1[1]+i*b2[1]));ctx.lineTo(sx(n*b1[0]+i*b2[0]),sy(n*b1[1]+i*b2[1]));ctx.stroke();
    }
    ctx.restore();
  };
  P.vec=function(x,y,color,label,fx=0,fy=0){
    const x0=sx(fx),y0=sy(fy),x1=sx(x),y1=sy(y);
    ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=3;
    ctx.beginPath();ctx.moveTo(x0,y0);ctx.lineTo(x1,y1);ctx.stroke();
    const ang=Math.atan2(y1-y0,x1-x0),h=13;
    ctx.beginPath();ctx.moveTo(x1,y1);
    ctx.lineTo(x1-h*Math.cos(ang-.4),y1-h*Math.sin(ang-.4));
    ctx.lineTo(x1-h*Math.cos(ang+.4),y1-h*Math.sin(ang+.4));
    ctx.closePath();ctx.fill();
    if(label){ctx.font='bold 22px sans-serif';ctx.fillText(label,x1+8,y1-6);}
  };
  P.poly=function(pts,fill,stroke){
    ctx.beginPath();pts.forEach((p,i)=>{const X=sx(p[0]),Y=sy(p[1]);i?ctx.lineTo(X,Y):ctx.moveTo(X,Y);});ctx.closePath();
    if(fill){ctx.fillStyle=fill;ctx.fill();}if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=2;ctx.stroke();}
  };
  P.dot=function(x,y,color,r=7){ctx.fillStyle=color;ctx.beginPath();ctx.arc(sx(x),sy(y),r,0,7);ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.stroke();};
  P.lineDir=function(dx,dy,color,dash=true){const L=20;ctx.strokeStyle=color;ctx.lineWidth=2.5;if(dash)ctx.setLineDash([8,5]);
    ctx.beginPath();ctx.moveTo(sx(-L*dx),sy(-L*dy));ctx.lineTo(sx(L*dx),sy(L*dy));ctx.stroke();ctx.setLineDash([]);};
  P.circle=function(transform,color,fill){ctx.strokeStyle=color;ctx.lineWidth=2.4;if(fill){ctx.fillStyle=fill;}ctx.beginPath();
    for(let i=0;i<=72;i++){const t=i/72*2*Math.PI;let p=[Math.cos(t),Math.sin(t)];if(transform)p=transform(p);const X=sx(p[0]),Y=sy(p[1]);i?ctx.lineTo(X,Y):ctx.moveTo(X,Y);}
    ctx.closePath();if(fill)ctx.fill();ctx.stroke();};
  P.rightangle=function(o0,d1,d2,color){ // small right-angle mark at point o0 between dirs
    const s=0.28;const a=[o0[0]+d1[0]*s,o0[1]+d1[1]*s],b=[o0[0]+d2[0]*s,o0[1]+d2[1]*s],cc=[a[0]+d2[0]*s,a[1]+d2[1]*s];
    ctx.strokeStyle=color;ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(sx(a[0]),sy(a[1]));ctx.lineTo(sx(cc[0]),sy(cc[1]));ctx.lineTo(sx(b[0]),sy(b[1]));ctx.stroke();};
  P.txt=function(x,y,s,color){ctx.fillStyle=color||'#333';ctx.font='14px sans-serif';ctx.fillText(s,sx(x),sy(y));};
  return P;
}
function attachDrag(canvas,P,handles,redraw){
  let active=-1;
  function pick(wx,wy){let best=-1,bd=0.6;handles.forEach((h,i)=>{const[hx,hy]=h.get();const d=Math.hypot(wx-hx,wy-hy);if(d<bd){bd=d;best=i;}});return best;}
  function down(e){const[wx,wy]=P.mouseWorld(e);active=pick(wx,wy);if(active>=0)e.preventDefault();}
  function move(e){if(active<0)return;const[wx,wy]=P.mouseWorld(e);handles[active].set(wx,wy);redraw();e.preventDefault();}
  function up(){active=-1;}
  canvas.addEventListener('mousedown',down);window.addEventListener('mousemove',move);window.addEventListener('mouseup',up);
  canvas.addEventListener('touchstart',down,{passive:false});canvas.addEventListener('touchmove',move,{passive:false});window.addEventListener('touchend',up);
}

/* ---------- RREF（带步骤） ---------- */
function rrefSteps(M0){
  const A=M0.map(r=>r.slice()),rows=A.length,cols=A[0].length;
  const steps=[{op:'初始矩阵',M:A.map(r=>r.slice())}];let lead=0;
  for(let r=0;r<rows;r++){
    if(lead>=cols)break;let i=r;
    while(Math.abs(A[i][lead])<1e-9){i++;if(i===rows){i=r;lead++;if(lead>=cols)return steps;}}
    if(i!==r){[A[i],A[r]]=[A[r],A[i]];steps.push({op:`R${r+1} ↔ R${i+1}（选主元）`,M:A.map(x=>x.slice())});}
    const lv=A[r][lead];
    if(Math.abs(lv-1)>1e-9){A[r]=A[r].map(x=>x/lv);steps.push({op:`R${r+1} → (1/${toFrac(lv)})·R${r+1}（主元归一）`,M:A.map(x=>x.slice())});}
    for(let j=0;j<rows;j++)if(j!==r){const f=A[j][lead];if(Math.abs(f)>1e-9){A[j]=A[j].map((x,k)=>x-f*A[r][k]);steps.push({op:`R${j+1} → R${j+1} − (${toFrac(f)})·R${r+1}`,M:A.map(x=>x.slice())});}}
    lead++;
  }
  return steps;
}
function matToStr(M){return M.map(r=>'[ '+r.map(x=>{let v=Math.abs(x)<1e-9?0:x;return toFrac(v).padStart(5);}).join('  ')+' ]').join('\n');}
function rankOf(M){const R=rrefSteps(M);const last=R[R.length-1].M;let r=0;last.forEach(row=>{if(row.some(x=>Math.abs(x)>1e-9))r++;});return r;}

/* ===================== 第一章 ===================== */
(function(){
  const cv=document.getElementById('basisCv');if(!cv)return;const P=makePlane(cv);
  let b1=[2,1],b2=[-1,2],t=[2,3];const out=document.getElementById('basisOut');
  function solve(){const det=b1[0]*b2[1]-b1[1]*b2[0];if(Math.abs(det)<1e-9)return null;
    return[(t[0]*b2[1]-t[1]*b2[0])/det,(b1[0]*t[1]-b1[1]*t[0])/det,det];}
  function draw(){
    P.clear();P.grid();P.skewgrid(b1,b2,P.accent);
    P.vec(b1[0],b1[1],P.accent,'b₁');P.vec(b2[0],b2[1],'#16a34a','b₂');
    const s=solve();
    if(s){const[a,b]=s;P.poly([[0,0],[a*b1[0],a*b1[1]],[t[0],t[1]],[b*b2[0],b*b2[1]]],'rgba(79,70,229,.10)',null);}
    P.dot(t[0],t[1],'#dc2626',8);P.txt(t[0]+0.15,t[1]+0.15,'t','#dc2626');
    out.innerHTML=s?`b₁=(${fmt(b1[0])}, ${fmt(b1[1])})　b₂=(${fmt(b2[0])}, ${fmt(b2[1])})<br>det[b₁ b₂]=<b>${fmt(s[2])}</b>（≠0 → 是基）<br>t 坐标 [t]<sub>B</sub> = (<b>${toFrac(s[0])}</b>, <b>${toFrac(s[1])}</b>)`
      :`det = <b>0</b> → b₁ ∥ b₂，<span style="color:#dc2626">线性相关，不构成基</span>，坐标不唯一。`;
  }
  attachDrag(cv,P,[{get:()=>b1,set:(x,y)=>b1=[x,y]},{get:()=>b2,set:(x,y)=>b2=[x,y]},{get:()=>t,set:(x,y)=>t=[x,y]}],draw);
  const r=document.getElementById('basisReset');if(r)r.onclick=()=>{b1=[2,1];b2=[-1,2];t=[2,3];draw();};
  const d=document.getElementById('basisDep');if(d)d.onclick=()=>{b1=[2,1];b2=[-2,-1];t=[2,3];draw();};
  draw();
})();
(function(){
  const cv=document.getElementById('cobCv');if(!cv)return;const P=makePlane(cv);
  let v=[2.5,1.5],theta=35*Math.PI/180;const out=document.getElementById('cobOut');
  const sl=document.getElementById('cobTheta'),sv=document.getElementById('cobThetaV');
  function draw(){
    P.clear();P.grid();
    const c1=[Math.cos(theta),Math.sin(theta)],c2=[-Math.sin(theta),Math.cos(theta)];
    P.skewgrid(c1,c2,P.accent);P.vec(c1[0],c1[1],P.accent,'c₁');P.vec(c2[0],c2[1],'#16a34a','c₂');P.vec(v[0],v[1],'#dc2626','v');
    const a=Math.cos(theta)*v[0]+Math.sin(theta)*v[1],b=-Math.sin(theta)*v[0]+Math.cos(theta)*v[1];
    out.innerHTML=`标准坐标 [v] = (<b>${fmt(v[0])}</b>, <b>${fmt(v[1])}</b>)<br>新基坐标 [v]<sub>C</sub> = (<b>${fmt(a)}</b>, <b>${fmt(b)}</b>)<br><span style="font-size:11px">[v]<sub>C</sub> = R(−θ)·v</span>`;
  }
  if(sl)sl.oninput=()=>{theta=sl.value*Math.PI/180;sv.textContent=sl.value+'°';draw();};
  attachDrag(cv,P,[{get:()=>v,set:(x,y)=>v=[x,y]}],draw);draw();
})();

/* ===================== 第二章 ===================== */
function transformLab(ids){
  const cv=document.getElementById(ids.cv);if(!cv)return null;const P=makePlane(cv);
  const ins=ids.inputs.map(id=>document.getElementById(id)),out=document.getElementById(ids.out);
  const shape=[[0,0],[1,0],[1,1.6],[0.45,1.6],[0.45,0.9],[0.78,0.9],[0.78,0.6],[0.45,0.6],[0.45,0],[0,0]];
  const M=()=>ins.map(i=>parseFloat(i.value)||0);
  const apply=(A,p)=>[A[0]*p[0]+A[1]*p[1],A[2]*p[0]+A[3]*p[1]];
  const inv=A=>{const det=A[0]*A[3]-A[1]*A[2];return Math.abs(det)<1e-9?null:[A[3]/det,-A[1]/det,-A[2]/det,A[0]/det];};
  function draw(useInv){
    P.clear();P.grid();const A=M();const det=A[0]*A[3]-A[1]*A[2];let T=A;
    if(useInv){T=inv(A);if(!T){out.innerHTML=`det=0，<span style="color:#dc2626">奇异，逆不存在</span>`;}}
    P.poly(shape,'rgba(120,120,140,.08)','#bbb');
    if(T){P.poly(shape.map(p=>apply(T,p)),'rgba(79,70,229,.14)',P.accent);
      const c1=apply(T,[1,0]),c2=apply(T,[0,1]);P.vec(c1[0],c1[1],P.accent,'Ae₁');P.vec(c2[0],c2[1],'#16a34a','Ae₂');}
    out.innerHTML=`det A = <b>${fmt(det)}</b>　${Math.abs(det)<1e-9?'<span style="color:#dc2626">奇异</span>':(det<0?'<span style="color:#d97706">定向翻转</span>':'保持定向')}<br>面积缩放 ×|det| = <b>${fmt(Math.abs(det))}</b>`;
  }
  ins.forEach(i=>i.oninput=()=>draw(false));
  return{draw,setM:m=>{ins.forEach((inp,i)=>inp.value=fmt(m[i]));draw(false);}};
}
(function(){
  const lab=transformLab({cv:'t1Cv',inputs:['t1a','t1b','t1c','t1d'],out:'t1Out'});if(!lab)return;
  const c=Math.cos(Math.PI/6),s=Math.sin(Math.PI/6);
  const pr={id:[1,0,0,1],rot:[c,-s,s,c],refl:[1,0,0,-1],scale:[1.6,0,0,0.6],shear:[1,0.8,0,1],proj:[1,0,0,0]};
  document.querySelectorAll('[data-t1]').forEach(b=>b.onclick=()=>lab.setM(pr[b.dataset.t1]));lab.draw(false);
})();
(function(){
  const lab=transformLab({cv:'t2Cv',inputs:['t2a','t2b','t2c','t2d'],out:'t2Out'});if(!lab)return;
  const ap=document.getElementById('t2apply'),iv=document.getElementById('t2inv'),rs=document.getElementById('t2reset');
  if(ap)ap.onclick=()=>lab.draw(false);if(iv)iv.onclick=()=>lab.draw(true);if(rs)rs.onclick=()=>lab.setM([2,1,1,2]);lab.draw(false);
})();

/* ===================== 第三章 ===================== */
(function(){
  const grid=document.getElementById('gjGrid');if(!grid)return;
  const init=[[1,2,1,2],[2,5,3,5],[0,1,1,1]],ex1=[[2,1,-1,8],[-3,-1,2,-11],[-2,1,2,-3]];
  let inputs=[];
  function build(M){grid.innerHTML='';inputs=[];M.forEach(row=>{const ri=[];row.forEach(v=>{const inp=document.createElement('input');inp.value=v;grid.appendChild(inp);ri.push(inp);});inputs.push(ri);});}
  const readM=()=>inputs.map(r=>r.map(i=>parseFloat(i.value)||0));
  let steps=[],idx=0;
  const opEl=document.getElementById('gjOp'),matEl=document.getElementById('gjMat'),vEl=document.getElementById('gjVerdict');
  function start(){steps=rrefSteps(readM());idx=0;render();}
  function render(){
    const st=steps[idx];opEl.textContent=`步骤 ${idx}/${steps.length-1}：${st.op}`;matEl.textContent=matToStr(st.M);
    if(idx===steps.length-1){
      const A=st.M.map(r=>r.slice(0,r.length-1));const rA=rankOf(A.map(r=>r.slice())),rAb=rankOf(st.M.map(r=>r.slice())),n=A[0].length;
      vEl.style.display='block';
      if(rA<rAb){vEl.className='verdict n';vEl.textContent='RREF：rank A < rank[A|b] → 无解（出现矛盾行）';}
      else if(rA===n){vEl.className='verdict u';vEl.textContent=`RREF：rank = 变量数 ${n} → 唯一解`;}
      else{vEl.className='verdict i';vEl.textContent=`RREF：rank ${rA} < 变量数 ${n} → 无穷多解（${n-rA} 个自由变量）`;}
    }else vEl.style.display='none';
  }
  const bs=document.getElementById('gjStart'),bt=document.getElementById('gjStep'),ba=document.getElementById('gjAll'),be=document.querySelector('[data-gj="ex1"]');
  if(bs)bs.onclick=start;if(bt)bt.onclick=()=>{if(!steps.length)start();else if(idx<steps.length-1){idx++;render();}};
  if(ba)ba.onclick=()=>{if(!steps.length)start();idx=steps.length-1;render();};
  if(be)be.onclick=()=>{build(ex1);start();};
  build(init);start();
})();
(function(){
  const grid=document.getElementById('rkGrid');if(!grid)return;
  const pr={uniq:[[1,1,2],[1,-1,0]],inf:[[1,1,2],[2,2,4]],none:[[1,1,2],[1,1,5]]};
  let inputs=[];
  function build(M){grid.innerHTML='';inputs=[];M.forEach(row=>{const ri=[];row.forEach(v=>{const inp=document.createElement('input');inp.value=v;inp.oninput=update;grid.appendChild(inp);ri.push(inp);});inputs.push(ri);});}
  const readM=()=>inputs.map(r=>r.map(i=>parseFloat(i.value)||0));
  const out=document.getElementById('rkOut'),vEl=document.getElementById('rkVerdict'),P=makePlane(document.getElementById('rkCv'));
  function seg(a,b,c){const{xmin,xmax,ymin,ymax}=P.o;if(Math.abs(b)>1e-9)return[[xmin,(c-a*xmin)/b],[xmax,(c-a*xmax)/b]];if(Math.abs(a)>1e-9)return[[c/a,ymin],[c/a,ymax]];return null;}
  function update(){
    const M=readM(),A=M.map(r=>[r[0],r[1]]);
    const rA=rankOf(A.map(r=>r.slice())),rAb=rankOf(M.map(r=>r.slice()));
    out.innerHTML=`rank A = <b>${rA}</b>　rank[A|b] = <b>${rAb}</b>　(n = 2)`;
    if(rA<rAb){vEl.className='verdict n';vEl.textContent='无解（两直线平行不重合）';}
    else if(rA===2){vEl.className='verdict u';vEl.textContent='唯一解（两直线相交于一点）';}
    else{vEl.className='verdict i';vEl.textContent='无穷多解（两直线重合）';}
    P.clear();P.grid();const cols=['#4f46e5','#16a34a'];
    M.forEach((r,i)=>{const s=seg(r[0],r[1],r[2]);if(s){P.ctx.strokeStyle=cols[i];P.ctx.lineWidth=3;P.ctx.beginPath();P.ctx.moveTo(P.sx(s[0][0]),P.sy(s[0][1]));P.ctx.lineTo(P.sx(s[1][0]),P.sy(s[1][1]));P.ctx.stroke();}});
    if(rA===2){const d=A[0][0]*A[1][1]-A[0][1]*A[1][0];const x=(M[0][2]*A[1][1]-M[1][2]*A[0][1])/d,y=(A[0][0]*M[1][2]-A[1][0]*M[0][2])/d;P.dot(x,y,'#dc2626',7);}
  }
  document.querySelectorAll('[data-rk]').forEach(b=>b.onclick=()=>{build(pr[b.dataset.rk]);update();});
  build(pr.uniq);update();
})();
(function(){
  const cv=document.getElementById('nsCv');if(!cv)return;const P=makePlane(cv);
  const ins=['nsa','nsb','nsc','nsd'].map(id=>document.getElementById(id)),out=document.getElementById('nsOut');
  function draw(){
    const a=ins.map(i=>parseFloat(i.value)||0),c1=[a[0],a[2]],c2=[a[1],a[3]],det=a[0]*a[3]-a[1]*a[2];
    P.clear();P.grid();
    if(Math.abs(det)>1e-9){P.ctx.fillStyle='rgba(79,70,229,.07)';P.ctx.fillRect(0,0,P.W,P.H);
      out.innerHTML=`det = <b>${fmt(det)}</b> (≠0) → 满秩<br>Col A = ℝ²（整个平面）<br>Nul A = {0}　rank=2, nullity=0`;}
    else{let d=(Math.hypot(c1[0],c1[1])>1e-9)?c1:c2;
      if(Math.hypot(d[0],d[1])<1e-9){out.innerHTML=`零矩阵：Col A = {0}, Nul A = ℝ²`;P.dot(0,0,'#dc2626');return;}
      P.lineDir(d[0],d[1],'rgba(79,70,229,.5)');
      let nd=(Math.abs(a[0])>1e-9||Math.abs(a[1])>1e-9)?[a[1],-a[0]]:[a[3],-a[2]];P.lineDir(nd[0],nd[1],'#dc2626');
      out.innerHTML=`det = <b>0</b> → 奇异<br>Col A = 直线 span{(${fmt(d[0])},${fmt(d[1])})}<br>Nul A = 红线 span{(${fmt(nd[0])},${fmt(nd[1])})}<br>rank=1, nullity=1`;}
    P.vec(c1[0],c1[1],P.accent,'a₁');P.vec(c2[0],c2[1],'#16a34a','a₂');
  }
  ins.forEach(i=>i.oninput=draw);
  const pr={full:[1,2,3,4],sing:[1,2,2,4],zero:[0,0,0,0]};
  document.querySelectorAll('[data-ns]').forEach(b=>b.onclick=()=>{const p=pr[b.dataset.ns];ins.forEach((inp,i)=>inp.value=p[i]);draw();});
  draw();
})();

/* ===================== 第四章 ===================== */
(function(){
  const cv=document.getElementById('detCv');if(!cv)return;const P=makePlane(cv);
  let a1=[3,1],a2=[1,2];const out=document.getElementById('detOut');
  function draw(){
    const det=a1[0]*a2[1]-a1[1]*a2[0];P.clear();P.grid();
    P.poly([[0,0],a1,[a1[0]+a2[0],a1[1]+a2[1]],a2],det>=0?'rgba(79,70,229,.18)':'rgba(217,119,6,.20)',det>=0?P.accent:'#d97706');
    P.vec(a1[0],a1[1],P.accent,'a₁');P.vec(a2[0],a2[1],'#16a34a','a₂');
    out.innerHTML=`a₁=(${fmt(a1[0])},${fmt(a1[1])})　a₂=(${fmt(a2[0])},${fmt(a2[1])})<br>det = ${fmt(a1[0])}·${fmt(a2[1])} − ${fmt(a2[0])}·${fmt(a1[1])} = <b>${fmt(det)}</b><br>面积 = |det| = <b>${fmt(Math.abs(det))}</b>　${det>=0?'<span style="color:#4f46e5">逆时针(+)</span>':'<span style="color:#d97706">顺时针(−)</span>'}`;
  }
  attachDrag(cv,P,[{get:()=>a1,set:(x,y)=>a1=[x,y]},{get:()=>a2,set:(x,y)=>a2=[x,y]}],draw);
  const r=document.getElementById('detReset');if(r)r.onclick=()=>{a1=[3,1];a2=[1,2];draw();};
  const f=document.getElementById('detFlip');if(f)f.onclick=()=>{[a1,a2]=[a2,a1];draw();};draw();
})();
(function(){
  const cv=document.getElementById('crCv');if(!cv)return;const P=makePlane(cv);
  let a1=[3,1],a2=[1,3],b=[3.5,2.5];const out=document.getElementById('crOut');
  function draw(){
    const det=a1[0]*a2[1]-a1[1]*a2[0],d1=b[0]*a2[1]-b[1]*a2[0],d2=a1[0]*b[1]-a1[1]*b[0];
    P.clear();P.grid();
    P.poly([[0,0],a1,[a1[0]+a2[0],a1[1]+a2[1]],a2],'rgba(120,120,140,.10)','#aaa');
    P.poly([[0,0],b,[b[0]+a2[0],b[1]+a2[1]],a2],'rgba(79,70,229,.16)',P.accent);
    P.vec(a1[0],a1[1],'#16a34a','a₁');P.vec(a2[0],a2[1],'#16a34a','a₂');P.vec(b[0],b[1],'#dc2626','b');
    const x1=Math.abs(det)<1e-9?NaN:d1/det,x2=Math.abs(det)<1e-9?NaN:d2/det;
    out.innerHTML=`det A = <b>${fmt(det)}</b>　det A₁ = ${fmt(d1)}　det A₂ = ${fmt(d2)}<br>x₁ = ${fmt(d1)}/${fmt(det)} = <b>${isNaN(x1)?'—':toFrac(x1)}</b><br>x₂ = ${fmt(d2)}/${fmt(det)} = <b>${isNaN(x2)?'—':toFrac(x2)}</b>`;
  }
  attachDrag(cv,P,[{get:()=>a1,set:(x,y)=>a1=[x,y]},{get:()=>a2,set:(x,y)=>a2=[x,y]},{get:()=>b,set:(x,y)=>b=[x,y]}],draw);
  const r=document.getElementById('crReset');if(r)r.onclick=()=>{a1=[3,1];a2=[1,3];b=[3.5,2.5];draw();};draw();
})();
(function(){
  const cv=document.getElementById('volCv');if(!cv)return;const P=makePlane(cv);
  const sl={a:document.getElementById('v_a'),b:document.getElementById('v_b'),c:document.getElementById('v_c'),d:document.getElementById('v_d')};
  const vv={a:document.getElementById('v_aV'),b:document.getElementById('v_bV'),c:document.getElementById('v_cV'),d:document.getElementById('v_dV')};
  const out=document.getElementById('volOut');
  function draw(){
    const a=+sl.a.value,b=+sl.b.value,c=+sl.c.value,d=+sl.d.value;
    vv.a.textContent=a.toFixed(2);vv.b.textContent=b.toFixed(2);vv.c.textContent=c.toFixed(2);vv.d.textContent=d.toFixed(2);
    const det=a*d-b*c;P.clear();P.grid();
    P.circle(null,'#bbb');P.circle(p=>[a*p[0]+b*p[1],c*p[0]+d*p[1]],P.accent,'rgba(79,70,229,.12)');
    P.vec(a,c,P.accent,'Ae₁');P.vec(b,d,'#16a34a','Ae₂');
    out.innerHTML=`det A = <b>${det.toFixed(3)}</b><br>原单位圆面积 = π ≈ 3.142<br>变换后椭圆面积 = π·|det| ≈ <b>${(Math.PI*Math.abs(det)).toFixed(3)}</b>`;
  }
  Object.values(sl).forEach(s=>s.oninput=draw);draw();
})();

/* ===================== 第五章 特征值 ===================== */
(function(){
  const cv=document.getElementById('eigCv');if(!cv)return;const P=makePlane(cv);
  const ins=['eiga','eigb','eigc','eigd'].map(id=>document.getElementById(id)),out=document.getElementById('eigOut');
  let x=[2,1];
  function draw(){
    const a=ins.map(i=>parseFloat(i.value)||0),A=[[a[0],a[1]],[a[2],a[3]]];
    const Ax=matVec(A,x);P.clear();P.grid();
    const e=eig2x2(A);
    if(e.real){e.vecs.forEach((v,i)=>P.lineDir(v[0],v[1],i?'rgba(22,163,74,.5)':'rgba(79,70,229,.5)'));}
    P.vec(x[0],x[1],'#dc2626','x');P.vec(Ax[0],Ax[1],P.accent,'Ax');
    const cross=x[0]*Ax[1]-x[1]*Ax[0],para=Math.abs(cross)<0.06*(Math.hypot(...x)*Math.hypot(...Ax)+1e-9);
    let html='';
    if(e.real)html+=`λ₁=<b>${fmt(e.vals[0])}</b>　λ₂=<b>${fmt(e.vals[1])}</b><br>特征向量(虚线)：v₁=(${fmt(e.vecs[0][0])},${fmt(e.vecs[0][1])}), v₂=(${fmt(e.vecs[1][0])},${fmt(e.vecs[1][1])})<br>`;
    else html+=`特征值为<span style="color:#d97706">复数</span>（含旋转成分，无实特征方向）<br>`;
    html+=para?`<span style="color:#16a34a;font-weight:700">✓ Ax ∥ x：x 是特征向量！</span>`:`拖动 x 直到 Ax 与 x 共线（落在虚线上）`;
    out.innerHTML=html;
  }
  ins.forEach(i=>i.oninput=draw);
  attachDrag(cv,P,[{get:()=>x,set:(X,Y)=>x=[X,Y]}],draw);
  const pr={shear:[2,1,0,1],sym:[2,1,1,2],rot:[0,-1,1,0],diag:[2,0,0,0.5]};
  document.querySelectorAll('[data-eig]').forEach(b=>b.onclick=()=>{const p=pr[b.dataset.eig];ins.forEach((inp,i)=>inp.value=p[i]);draw();});
  draw();
})();
(function(){
  const cv=document.getElementById('powCv');if(!cv)return;const P=makePlane(cv);
  const A=[[2,1],[1,2]];let x=[1,0.2],hist=[],playing=false,raf=null;
  const out=document.getElementById('powOut');
  function norm(v){const n=Math.hypot(v[0],v[1])||1;return[v[0]/n,v[1]/n];}
  function step(){let Ax=matVec(A,x);const lam=(Ax[0]*x[0]+Ax[1]*x[1]);x=norm(Ax);hist.push(x.slice());if(hist.length>40)hist.shift();draw(lam);}
  function draw(lam){
    P.clear();P.grid();const e=eig2x2(A);
    P.lineDir(e.vecs[0][0],e.vecs[0][1],'rgba(22,163,74,.45)');
    hist.forEach((h,i)=>{P.ctx.globalAlpha=(i+1)/hist.length*0.5;P.vec(h[0]*3,h[1]*3,'rgba(79,70,229,.5)');});
    P.ctx.globalAlpha=1;P.vec(x[0]*3,x[1]*3,'#dc2626','xₖ');
    out.innerHTML=`A = [[2,1],[1,2]]，主特征值 λ=3（向量 (1,1)/√2）<br>迭代次数 k=<b>${hist.length}</b>　瑞利商 ≈ <b>${lam?fmt(lam):'—'}</b><br>红箭头不断转向绿色主特征方向。`;
  }
  const sBtn=document.getElementById('powStep'),pBtn=document.getElementById('powPlay'),rBtn=document.getElementById('powReset');
  if(sBtn)sBtn.onclick=step;
  if(pBtn)pBtn.onclick=()=>{playing=!playing;pBtn.textContent=playing?'⏸ 暂停':'▶ 自动迭代';
    function loop(){if(!playing)return;step();raf=setTimeout(()=>requestAnimationFrame(loop),420);}if(playing)loop();};
  if(rBtn)rBtn.onclick=()=>{x=[1,0.2];hist=[];playing=false;if(pBtn)pBtn.textContent='▶ 自动迭代';draw();};
  draw();
})();

/* ===================== 第六章 内积空间 ===================== */
(function(){
  const cv=document.getElementById('projCv');if(!cv)return;const P=makePlane(cv);
  let a=[3,1],b=[1.5,3];const out=document.getElementById('projOut');
  function draw(){
    P.clear();P.grid();const aa=a[0]*a[0]+a[1]*a[1],ab=a[0]*b[0]+a[1]*b[1],t=ab/aa;const p=[t*a[0],t*a[1]];
    P.lineDir(a[0],a[1],'rgba(79,70,229,.35)');
    P.ctx.strokeStyle='#d97706';P.ctx.setLineDash([5,4]);P.ctx.lineWidth=2;P.ctx.beginPath();P.ctx.moveTo(P.sx(b[0]),P.sy(b[1]));P.ctx.lineTo(P.sx(p[0]),P.sy(p[1]));P.ctx.stroke();P.ctx.setLineDash([]);
    P.vec(a[0],a[1],P.accent,'a');P.vec(b[0],b[1],'#dc2626','b');P.vec(p[0],p[1],'#16a34a','p');
    out.innerHTML=`⟨a,b⟩ = <b>${fmt(ab)}</b>　⟨a,a⟩ = <b>${fmt(aa)}</b><br>投影系数 t = ⟨a,b⟩/⟨a,a⟩ = <b>${toFrac(t)}</b><br>p = proj<sub>a</sub>b = (<b>${fmt(p[0])}</b>, <b>${fmt(p[1])}</b>)<br>残差 b−p ⟂ a（橙色虚线垂直于直线）`;
  }
  attachDrag(cv,P,[{get:()=>a,set:(x,y)=>a=[x,y]},{get:()=>b,set:(x,y)=>b=[x,y]}],draw);
  const r=document.getElementById('projReset');if(r)r.onclick=()=>{a=[3,1];b=[1.5,3];draw();};draw();
})();
(function(){
  const cv=document.getElementById('gsCv');if(!cv)return;const P=makePlane(cv);
  let a1=[3,0.5],a2=[1.5,2.5];const out=document.getElementById('gsOut');
  function draw(){
    P.clear();P.grid();
    const u1=a1.slice();const u1u1=u1[0]*u1[0]+u1[1]*u1[1],u1a2=u1[0]*a2[0]+u1[1]*a2[1],t=u1a2/u1u1;
    const proj=[t*u1[0],t*u1[1]],u2=[a2[0]-proj[0],a2[1]-proj[1]];
    const n1=Math.hypot(...u1)||1,n2=Math.hypot(...u2)||1,q1=[u1[0]/n1,u1[1]/n1],q2=[u2[0]/n2,u2[1]/n2];
    P.ctx.strokeStyle='#d97706';P.ctx.setLineDash([5,4]);P.ctx.lineWidth=1.8;P.ctx.beginPath();P.ctx.moveTo(P.sx(a2[0]),P.sy(a2[1]));P.ctx.lineTo(P.sx(proj[0]),P.sy(proj[1]));P.ctx.stroke();P.ctx.setLineDash([]);
    P.vec(a1[0],a1[1],'rgba(79,70,229,.45)','a₁');P.vec(a2[0],a2[1],'rgba(220,38,38,.45)','a₂');
    P.vec(u2[0],u2[1],'#16a34a','u₂');P.vec(q1[0]*1.5,q1[1]*1.5,P.accent,'q₁');P.vec(q2[0]*1.5,q2[1]*1.5,'#16a34a','q₂');
    out.innerHTML=`u₁ = a₁<br>u₂ = a₂ − (⟨u₁,a₂⟩/⟨u₁,u₁⟩)u₁ = (<b>${fmt(u2[0])}</b>, <b>${fmt(u2[1])}</b>)<br>单位化 q₁⟂q₂，验证 ⟨q₁,q₂⟩ = <b>${fmt(q1[0]*q2[0]+q1[1]*q2[1])}</b> ≈ 0`;
  }
  attachDrag(cv,P,[{get:()=>a1,set:(x,y)=>a1=[x,y]},{get:()=>a2,set:(x,y)=>a2=[x,y]}],draw);
  const r=document.getElementById('gsReset');if(r)r.onclick=()=>{a1=[3,0.5];a2=[1.5,2.5];draw();};draw();
})();

/* ===================== 第七章 谱定理 / SVD ===================== */
(function(){
  const cv=document.getElementById('specCv');if(!cv)return;const P=makePlane(cv);
  const ins=['spa','spb','spd'].map(id=>document.getElementById(id)),out=document.getElementById('specOut');
  function draw(){
    const a=parseFloat(ins[0].value)||0,b=parseFloat(ins[1].value)||0,d=parseFloat(ins[2].value)||0;
    const A=[[a,b],[b,d]];P.clear();P.grid();
    P.circle(null,'#bbb');P.circle(p=>matVec(A,p),P.accent,'rgba(79,70,229,.10)');
    const e=jacobiEigen(A);
    e.vectors.forEach((v,i)=>{P.lineDir(v[0],v[1],i?'rgba(22,163,74,.55)':'rgba(79,70,229,.55)');
      const lv=e.values[i];P.vec(v[0]*lv,v[1]*lv,i?'#16a34a':P.accent,'λ'+(i+1)+'v');});
    out.innerHTML=`对称矩阵 S=[[${fmt(a)},${fmt(b)}],[${fmt(b)},${fmt(d)}]]<br>特征值 λ₁=<b>${fmt(e.values[0])}</b>, λ₂=<b>${fmt(e.values[1])}</b>（必为实数）<br>特征向量 v₁⟂v₂（虚线垂直）：椭圆主轴方向<br>⟨v₁,v₂⟩=<b>${fmt(e.vectors[0][0]*e.vectors[1][0]+e.vectors[0][1]*e.vectors[1][1])}</b> ≈ 0`;
  }
  ins.forEach(i=>i.oninput=draw);
  const pr={p1:[2,1,2],p2:[3,0,1],p3:[1,1.5,1]};document.querySelectorAll('[data-sp]').forEach(b=>b.onclick=()=>{const p=pr[b.dataset.sp];ins[0].value=p[0];ins[1].value=p[1];ins[2].value=p[2];draw();});
  draw();
})();
(function(){
  const cv=document.getElementById('svdCv');if(!cv)return;const P=makePlane(cv);
  const ins=['sva','svb','svc','svd'].map(id=>document.getElementById(id)),out=document.getElementById('svdOut');
  function draw(){
    const a=ins.map(i=>parseFloat(i.value)||0),A=[[a[0],a[1]],[a[2],a[3]]];
    P.clear();P.grid();P.circle(null,'#bbb');P.circle(p=>matVec(A,p),P.accent,'rgba(79,70,229,.10)');
    const ATA=matMul(transpose(A),A),e=jacobiEigen(ATA);
    const s2=[Math.max(0,e.values[1]),Math.max(0,e.values[0])],sig=s2.map(Math.sqrt);
    const v=[e.vectors[1],e.vectors[0]]; // 降序：v1对应大奇异值
    v.forEach((vi,i)=>{P.lineDir(vi[0],vi[1],i?'rgba(22,163,74,.4)':'rgba(79,70,229,.4)');});
    // 像：σ_i u_i = A v_i
    sig.forEach((s,i)=>{if(s>1e-6){const u=matVec(A,v[i]);P.vec(u[0],u[1],i?'#16a34a':P.accent,'σ'+(i+1)+'u');}});
    out.innerHTML=`A = [[${fmt(a[0])},${fmt(a[1])}],[${fmt(a[2])},${fmt(a[3])}]]<br>奇异值 σ₁=<b>${fmt(sig[0])}</b>, σ₂=<b>${fmt(sig[1])}</b>（恒≥0）<br>右奇异向量 v₁⟂v₂（输入端正交基，虚线）<br>A 把单位圆 → 半轴 σ₁,σ₂ 的椭圆：旋转·拉伸·旋转`;
  }
  ins.forEach(i=>i.oninput=draw);
  const pr={s1:[2,1,1,2],s2:[1,1,0,1],s3:[2,0,0,0.5]};document.querySelectorAll('[data-svd]').forEach(b=>b.onclick=()=>{const p=pr[b.dataset.svd];ins.forEach((inp,i)=>inp.value=p[i]);draw();});
  draw();
})();

/* ===================== 第八章 图论中的线性代数 ===================== */
/* 通用：画图 */
function paintGraph(ctx,W,H,nodes,edges,opt){
  opt=opt||{};ctx.clearRect(0,0,W,H);ctx.fillStyle='#fff';ctx.fillRect(0,0,W,H);
  const X=p=>p[0]*W,Y=p=>p[1]*H;
  ctx.strokeStyle='#c7c9da';ctx.lineWidth=2;
  edges.forEach(e=>{const A=nodes[e[0]],B=nodes[e[1]];ctx.beginPath();ctx.moveTo(X(A),Y(A));ctx.lineTo(X(B),Y(B));ctx.stroke();
    if(opt.directed){const mx=X(A)*0.4+X(B)*0.6,my=Y(A)*0.4+Y(B)*0.6,ang=Math.atan2(Y(B)-Y(A),X(B)-X(A));
      ctx.fillStyle='#9da0b8';ctx.beginPath();ctx.moveTo(mx,my);ctx.lineTo(mx-10*Math.cos(ang-.4),my-10*Math.sin(ang-.4));ctx.lineTo(mx-10*Math.cos(ang+.4),my-10*Math.sin(ang+.4));ctx.closePath();ctx.fill();}});
  nodes.forEach((p,i)=>{const r=opt.sizes?opt.sizes[i]:16,col=opt.colors?opt.colors[i]:'#4f46e5';
    ctx.fillStyle=col;ctx.beginPath();ctx.arc(X(p),Y(p),r,0,7);ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=2.5;ctx.stroke();
    ctx.fillStyle='#fff';ctx.font='bold 13px sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(opt.labels?opt.labels[i]:i,X(p),Y(p));});
  ctx.textAlign='start';ctx.textBaseline='alphabetic';
}
(function(){
  const cv=document.getElementById('lapCv');if(!cv)return;const ctx=cv.getContext('2d'),W=cv.width,H=cv.height;
  const nodes=[[0.13,0.25],[0.10,0.55],[0.20,0.82],[0.34,0.52],[0.66,0.50],[0.80,0.20],[0.90,0.52],[0.82,0.82]];
  const edges=[[0,1],[1,2],[0,3],[1,3],[2,3],[4,5],[4,6],[4,7],[5,6],[6,7],[3,4]];
  const n=8,A=Array.from({length:n},()=>Array(n).fill(0));
  edges.forEach(e=>{A[e[0]][e[1]]=1;A[e[1]][e[0]]=1;});
  const deg=A.map(r=>r.reduce((a,b)=>a+b,0));
  const L=A.map((r,i)=>r.map((v,j)=>i===j?deg[i]:-v));
  const out=document.getElementById('lapOut');let mode='graph';
  function render(){
    let colors=null,labels=['0','1','2','3','4','5','6','7'];
    if(mode==='fiedler'){const e=jacobiEigen(L);const f=e.vectors[1];colors=f.map(x=>x>=0?'#4f46e5':'#16a34a');
      out.innerHTML=`<b>Fiedler 向量</b>（L 第二小特征值 λ₂=${fmt(e.values[1])} 的特征向量）按符号给节点二分：<br><span style="color:#4f46e5">■ 正 = 社区 A</span>　<span style="color:#16a34a">■ 负 = 社区 B</span><br>λ₂ 越小，两社区越"易切"。这正是谱聚类。`;}
    else if(mode==='lap'){out.innerHTML=`<b>拉普拉斯 L = D − A</b>（对角=度，非对角=−邻接）：<br><span class="matshow" style="font-size:11px">${matToStr(L).replace(/\n/g,'<br>')}</span><br>性质：行和=0，半正定，最小特征值=0。`;}
    else{out.innerHTML=`8 个节点、两个稠密社区，由边 3–4 这一座"桥"相连。<br>度向量 deg = [${deg.join(', ')}]。<br>点击下方按钮查看拉普拉斯矩阵与谱二分。`;}
    paintGraph(ctx,W,H,nodes,edges,{colors,labels});
  }
  document.querySelectorAll('[data-lap]').forEach(b=>b.onclick=()=>{mode=b.dataset.lap;render();});
  render();
})();
(function(){
  const cv=document.getElementById('prCv');if(!cv)return;const ctx=cv.getContext('2d'),W=cv.width,H=cv.height;
  const nodes=[[0.22,0.25],[0.55,0.18],[0.5,0.6],[0.2,0.78],[0.85,0.55]];
  const dir=[[0,1],[0,2],[1,2],[2,0],[3,2],[4,2],[2,4]];const n=5;
  const out=document.getElementById('prOut');const d=0.85;
  const outl=Array.from({length:n},()=>[]);dir.forEach(e=>outl[e[0]].push(e[1]));
  let r=Array(n).fill(1/n),iter=0;
  function step(){
    const nr=Array(n).fill((1-d)/n);
    for(let j=0;j<n;j++){const L=outl[j];if(L.length===0){for(let i=0;i<n;i++)nr[i]+=d*r[j]/n;}else L.forEach(i=>nr[i]+=d*r[j]/L.length);}
    r=nr;iter++;render();
  }
  function render(){
    const mx=Math.max(...r),sizes=r.map(v=>10+v/mx*22);
    const colors=r.map(v=>`rgba(79,70,229,${0.35+v/mx*0.65})`);
    paintGraph(ctx,W,H,nodes,dir,{directed:true,sizes,colors,labels:['A','B','C','D','E']});
    out.innerHTML=`阻尼 d=0.85，迭代 <b>${iter}</b> 次：r = [${r.map(v=>v.toFixed(3)).join(', ')}]<br>r = d·M·r + (1−d)/n。被指向最多的 <b>C</b> 得分最高。<br>这是 Google PageRank：平稳分布 = 转移矩阵主特征向量。`;
  }
  const s=document.getElementById('prStep'),p=document.getElementById('prPlay'),rs=document.getElementById('prReset');
  let playing=false;
  if(s)s.onclick=step;
  if(p)p.onclick=()=>{playing=!playing;p.textContent=playing?'⏸ 暂停':'▶ 迭代收敛';(function loop(){if(!playing)return;step();if(iter<40)setTimeout(()=>requestAnimationFrame(loop),500);else{playing=false;p.textContent='▶ 迭代收敛';}})();};
  if(rs)rs.onclick=()=>{r=Array(n).fill(1/n);iter=0;playing=false;if(p)p.textContent='▶ 迭代收敛';render();};
  render();
})();

/* ===================== Hero 背景 + 滚动 + 导航 ===================== */
(function(){
  const cv=document.getElementById('heroCanvas');if(cv){
    function size(){cv.width=cv.clientWidth;cv.height=cv.clientHeight;}size();window.addEventListener('resize',size);
    const ctx=cv.getContext('2d'),N=20,pts=[];for(let i=0;i<N;i++)pts.push({x:Math.random(),y:Math.random(),vx:(Math.random()-.5)*0.0006,vy:(Math.random()-.5)*0.0006});
    (function loop(){const W=cv.width,H=cv.height;ctx.clearRect(0,0,W,H);
      pts.forEach(p=>{p.x+=p.vx;p.y+=p.vy;if(p.x<0||p.x>1)p.vx*=-1;if(p.y<0||p.y>1)p.vy*=-1;});
      ctx.strokeStyle='rgba(79,70,229,.16)';ctx.lineWidth=1;
      for(let i=0;i<N;i++)for(let j=i+1;j<N;j++){const dx=(pts[i].x-pts[j].x)*W,dy=(pts[i].y-pts[j].y)*H,dd=Math.hypot(dx,dy);if(dd<150){ctx.globalAlpha=1-dd/150;ctx.beginPath();ctx.moveTo(pts[i].x*W,pts[i].y*H);ctx.lineTo(pts[j].x*W,pts[j].y*H);ctx.stroke();}}
      ctx.globalAlpha=1;ctx.fillStyle='rgba(79,70,229,.4)';pts.forEach(p=>{ctx.beginPath();ctx.arc(p.x*W,p.y*H,3,0,7);ctx.fill();});requestAnimationFrame(loop);})();
  }
  const io=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting)e.target.classList.add('show');}),{threshold:0.06});
  document.querySelectorAll('.topic').forEach(t=>io.observe(t));
  const prog=document.getElementById('progress');
  const navLinks=[...document.querySelectorAll('#nav a')];
  const secs=navLinks.map(a=>document.querySelector(a.getAttribute('href'))).filter(Boolean);
  function onScroll(){
    const h=document.documentElement,p=h.scrollTop/(h.scrollHeight-h.clientHeight);if(prog)prog.style.width=(p*100)+'%';
    let cur=0;secs.forEach((s,i)=>{if(s.getBoundingClientRect().top<170)cur=i;});
    navLinks.forEach(a=>a.classList.remove('active'));if(navLinks[cur])navLinks[cur].classList.add('active');
  }
  window.addEventListener('scroll',onScroll);onScroll();
  const aside=document.getElementById('aside'),mb=document.getElementById('menuBtn');
  if(mb)mb.onclick=()=>{
    const open=aside.classList.toggle('open');
    mb.setAttribute('aria-expanded',String(open));
  };
  navLinks.forEach(a=>a.onclick=()=>{
    if(aside)aside.classList.remove('open');
    if(mb)mb.setAttribute('aria-expanded','false');
  });
})();
