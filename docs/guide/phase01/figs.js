/* ---- Phase 1 解説テキストの図（値はすべてページ内で計算） ---- */

/* 図 1-1：配列の形を、箱の大きさで見る */
add("phase-1",[{t:"次元が増えるほど、同じ24個の数は「箱の積み重ね」になる",
 cap:"同じ24個の数を並べ替えた3つの形です（面積は軸の長さに比例させています）。下段は MNIST の64枚で、(64, 784) を (64, 1, 28, 28) に区切り直しても数の総数は変わりません。",
 html:()=>{const d=document.createElement("div");
  d.innerHTML=NARROW?
   flow([{lab:"(24,)",sub:"1次元",w:84,h:12,d:0},{op:"reshape(6, 4)",len:104},{lab:"(6, 4)",sub:"2次元",w:40,h:64,d:0,cls:"n"}],150,"24個の数：1次元から2次元")+
   flow([{lab:"(6, 4)",sub:"2次元",w:40,h:64,d:0,cls:"n"},{op:"reshape(2, 3, 4)",len:136},{lab:"(2, 3, 4)",sub:"3次元",w:48,h:40,d:24,cls:"n"}],150,"24個の数：2次元から3次元")+
   flow([{lab:"(64, 784)",sub:"1枚=784個",w:84,h:34,d:0},{op:"reshape(64, 1, 28, 28)",len:150},{lab:"(64,1,28,28)",sub:"B, C, H, W",w:30,h:40,d:26,cls:"w"}],160,"MNIST 64枚の形"):
   flow([{lab:"(24,)",sub:"1次元",w:120,h:12,d:0},{op:"reshape(6, 4)",len:120},{lab:"(6, 4)",sub:"2次元",w:48,h:72,d:0,cls:"n"},{op:"reshape(2, 3, 4)",len:128},{lab:"(2, 3, 4)",sub:"3次元",w:56,h:44,d:28,cls:"n"}],170,"同じ24個の数の形（1〜3次元）")+
   flow([{lab:"(64, 784)",sub:"1枚=1列784個",w:150,h:40,d:0},{op:"reshape(64, 1, 28, 28)",len:150},{lab:"(64, 1, 28, 28)",sub:"B, C, H, W",w:60,h:60,d:40,cls:"w"}],190,"MNIST 64枚の形");
  return d;}}]);

/* 図 2-1：reshape と transpose を触って比べる */
add("phase-3",[{t:"reshape は読む順番が変わらず、transpose は読む順番が入れ替わる",
 cap:"0〜23 の数を (2, 3, 4) に並べた配列 a です。つまみで操作を選ぶと、各マスの数が動きます。下の帯は、配列を先頭から読んだ順（メモリ上の並び順）です。reshape では 0, 1, 2, … のまま、transpose では順番が入れ替わります。えんじのマスは数 6 の行き先です。",
 html:()=>{
  const wrap=document.createElement("div"),host=document.createElement("div");wrap.append(host);
  const G=[
   {name:"元の配列 a",shape:"(2, 3, 4)",R:3,C:4,f:(k,r,c)=>12*k+4*r+c,idx:"6 は a[0, 1, 2]"},
   {name:"a.reshape(2, 4, 3)",shape:"(2, 4, 3)",R:4,C:3,f:(k,r,c)=>12*k+3*r+c,idx:"6 は [0, 2, 0]"},
   {name:"a.transpose(0, 2, 1)",shape:"(2, 4, 3)",R:4,C:3,f:(k,r,c)=>12*k+4*c+r,idx:"6 は [0, 2, 1]"}];
  const draw=m=>{const g=G[m],cs=NARROW?30:36,W=NARROW?400:640;let s="";
    const x0=[20,20+4*cs+(NARROW?20:40)];
    s+=T(20,22,g.name,"vt vb","start")+T(20,44,"shape "+g.shape+"　"+g.idx,"vs vw","start");
    for(let k=0;k<2;k++){const x=x0[k],y=88;
      s+=T(x,y-10,"枚 "+k,"vs","start");
      for(let r=0;r<g.R;r++)for(let c=0;c<g.C;c++){const v=g.f(k,r,c),hit=v===6;
        s+=`<rect class="cell" x="${x+c*cs}" y="${y+r*cs}" width="${cs-3}" height="${cs-3}" rx="4" style="fill:color-mix(in srgb,var(--navy) ${8+v*3.4}%,var(--surface));${hit?"stroke:var(--wine);stroke-width:3":""}"/>`+T(x+c*cs+(cs-3)/2,y+r*cs+cs/2+4,v,"vt vm"+(hit?" vw vb":""));}}
    const ys=270,w=(W-40)/24;s+=T(20,ys-10,"読んだ順（メモリ上の並び順）","vs","start");
    let i=0;for(let k=0;k<2;k++)for(let r=0;r<g.R;r++)for(let c=0;c<g.C;c++){const v=g.f(k,r,c),hit=v===6;
      s+=`<rect class="cell" x="${20+i*w}" y="${ys}" width="${w-2}" height="28" rx="3" style="fill:color-mix(in srgb,var(--navy) ${8+v*3.4}%,var(--surface));${hit?"stroke:var(--wine);stroke-width:2.5":""}"/>`+T(20+i*w+(w-2)/2,ys+19,v,"vs vm"+(hit?" vw vb":""));i++;}
    host.innerHTML=S(W,316,"reshape と transpose の違い",s);};
  const ctl=stepCtl({steps:G.map(g=>g.name),auto:false,label:"操作を選ぶ",onChange:i=>draw(i===null?1:i)});
  wrap.append(ctl);const r=ctl.querySelector("input");r.value=2;r.oninput();return wrap;}}]);

/* 図 2-2：手計算②の答えを図にする */
add("phase-4",[{t:"transpose(0, 2, 1) は、長さ3の軸と長さ4の軸を入れ替える",
 cap:"形 (2, 3, 4) の配列を transpose(0, 2, 1) したときの軸の動きです。0番目の軸（2）はそのまま、1番目と2番目の軸（3 と 4）が入れ替わります。a の [1, 2, 3] は、b の [1, 3, 2] へ動きます。",
 svg:(()=>{const W=NARROW?400:560,bw=NARROW?112:120,g=NARROW?126:140,x=i=>14+i*g,ex=i=>x(i)+bw/2;
  return S(W,270,"軸の入れ替え (2,3,4)→(2,4,3)",
  T(14,16,"元の a の軸（左から 軸0・軸1・軸2）","vs","start")+
  [["軸0","長さ2",""],["軸1","長さ3","n"],["軸2","長さ4","w"]].map((q,i)=>B(x(i),26,bw,44,q[0],q[1],q[2],i)).join("")+
  T(14,262,"b = a.transpose(0, 2, 1) の軸（軸0はそのまま）","vs","start")+
  [["軸0","長さ2",""],["軸1","長さ4","w"],["軸2","長さ3","n"]].map((q,i)=>B(x(i),190,bw,44,q[0],q[1],q[2],3+i)).join("")+
  A(`M${ex(0)} 72 V188`,"")+A(`M${ex(1)} 72 C ${ex(1)} 120, ${ex(2)} 140, ${ex(2)} 192`,"navy")+A(`M${ex(2)} 72 C ${ex(2)} 120, ${ex(1)} 140, ${ex(1)} 192`,"wine")+
  T(W-14,100,"軸1と軸2を","vs","end")+T(W-14,116,"入れ替える","vs","end"))})()}]);

/* 図 2-3：(B,C,H,W) → (B,H,W,C) */
add("phase-7",[{t:"チャンネル C を、軸の一番後ろへ動かす",
 cap:"transpose(0, 2, 3, 1) の読み方です。新しい並びの1番目から順に、元の何番目の軸を持ってくるかを書きます。B は0番目、H は2番目、W は3番目、C は1番目です。画像64枚の形 (64, 1, 28, 28) は (64, 28, 28, 1) になります。",
 svg:(()=>{const W=NARROW?400:560,bw=NARROW?84:104,g=NARROW?96:130,x=i=>14+i*g,ex=i=>x(i)+bw/2;
  return S(W,312,"(B,C,H,W) から (B,H,W,C) へ",
  T(14,16,"元の並び (B, C, H, W)","vs","start")+
  [["B","0 ・ 64",""],["C","1 ・ 1","w"],["H","2 ・ 28",""],["W","3 ・ 28",""]].map((q,i)=>B(x(i),26,bw,46,q[0],q[1],q[2],i)).join("")+
  T(14,298,"後の並び (B, H, W, C)","vs","start")+
  [["B","0 ・ 64",""],["H","2 ・ 28",""],["W","3 ・ 28",""],["C","1 ・ 1","w"]].map((q,i)=>B(x(i),224,bw,46,q[0],q[1],q[2],4+i)).join("")+
  A(`M${ex(0)} 74 V222`,"")+A(`M${ex(2)} 74 C ${ex(2)} 130, ${ex(1)} 150, ${ex(1)} 222`,"")+A(`M${ex(3)} 74 C ${ex(3)} 130, ${ex(2)} 150, ${ex(2)} 222`,"")+A(`M${ex(1)} 74 C ${ex(1)} 120, ${ex(3)} 160, ${ex(3)} 222`,"wine")+
  T(W-14,30+0,"","vs")+T(W-14,300+0,"","vs")+T(W-14,298,"transpose(0, 2, 3, 1)","vs vb","end"))})()}]);

/* 図 3-1：256点の波形を長さ16の窓に切って、行列にする */
add("phase-8",[{t:"256点の波形は、16個の窓になり、1窓が32個の数の行になる",verifyOk:"色だけ",
 cap:"リポジトリと同じ脈波の式（72 bpm）と、ゆっくりした頭の揺れを計算して描いています。上の波形を16点（0.5秒）ずつ16個の窓に切り、各窓を「時刻0のチャンネル0・時刻0のチャンネル1・時刻1のチャンネル0、…」の順に並べると、下の (16, 32) の表になります。えんじの枠は窓3です。",
 html:()=>{
  const N=256,FS=32,w=16,hr=72;const pulse=ph=>Math.exp(-((ph-.18)**2)/(2*.06**2))+.45*Math.exp(-((ph-.45)**2)/(2*.09**2));
  const ch0=[],ch1=[];for(let i=0;i<N;i++){const ph=((i/FS)*hr/60)%1;ch0.push(pulse(ph));ch1.push(.9*Math.sin(2*Math.PI*i/N*1.5+.6)*(.6+.4*Math.sin(2*Math.PI*i/N*3)));}
  const W=NARROW?400:640,x0=20,ww=(W-40)/N,top=34,hh=70,sel=3;let s="";
  for(let k=0;k<16;k++)s+=`<rect x="${x0+k*w*ww}" y="${top-6}" width="${w*ww}" height="${hh+12}" style="fill:var(--navy);opacity:${k%2?.10:.04}"/>`+(NARROW&&k%2?"":T(x0+(k+.5)*w*ww,top-12,k,"vs vm"));
  s+=`<rect x="${x0+sel*w*ww}" y="${top-6}" width="${w*ww}" height="${hh+12}" style="fill:none;stroke:var(--wine);stroke-width:2.5"/>`;
  const poly=(a,cls)=>`<polyline class="ln ${cls}" style="stroke-width:1.6" points="${a.map((v,i)=>(x0+i*ww).toFixed(1)+","+(top+hh-(v+1)/3.2*hh).toFixed(1)).join(" ")}"/>`;
  s+=poly(ch0,"navy")+poly(ch1,"wine dash");
  s+=legend(x0,top+hh+26,[["脈波（ch0）","navy"],["頭の動き（ch1）","wine",{dash:true}]],NARROW?150:190)+(NARROW?"":T(W-20,top+hh+30,"上の数字＝窓の番号","vs","end"));
  const cs=(W-40)/32,y0=top+hh+74,ch=NARROW?9:11;
  s+=T(x0,y0-14,"窓 → 1行32個の数（列ごとに 時刻×チャンネル）","vs","start");
  for(let k=0;k<16;k++)for(let j=0;j<32;j++){const t=Math.floor(j/2),c=j%2,i=k*w+t,v=(c?ch1[i]:ch0[i]);
    s+=`<rect x="${x0+j*cs}" y="${y0+k*ch}" width="${cs-1}" height="${ch-1}" style="fill:var(--${c?"wine":"navy"});opacity:${(.1+.8*Math.min(1,Math.max(0,(v+1)/3.2))).toFixed(2)}"/>`;}
  s+=`<rect x="${x0-2}" y="${y0+sel*ch-2}" width="${32*cs+3}" height="${ch+3}" style="fill:none;stroke:var(--wine);stroke-width:2.2"/>`;
  s+=T(x0,y0+16*ch+18,(NARROW?"列は ch0・ch1 が交互（紺・えんじ）":"紺の列＝ch0、えんじの列＝ch1 が交互に並ぶ（列 0 は時刻0の ch0、列 1 は時刻0の ch1）"),"vs","start");
  const d=document.createElement("div");d.innerHTML=S(W,y0+16*ch+34,"波形の窓分割 (N,2,256)→(N,16,32)",s);return d;}}]);
