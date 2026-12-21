"use strict";
// The five fan projectors share a pixel grid. Only integer coefficients leave this function.
const ViewProof = (() => {
  const N=512*512, Q=16384, angles=[0,45,90,135,22.5], geometry=[];
  function ensure(v) { if(!v) throw new Error("Invalid certificate input"); }
  function round(x) { const i=Math.floor(x);return x-i===.5?i+(i&1):Math.round(x); }
  function ray(id) {
    if(geometry[id])return geometry[id];
    const th=angles[id]*Math.PI/180, c=Math.cos(th),s=Math.sin(th),d=553.74/.2;
    const g0=new Uint8Array(N),g1=new Uint8Array(N);
    const a0=new Uint16Array(N),a1=new Uint16Array(N);
    let cap=0;
    for(let i=0;i<N;i++){
      const x=(i%512)-255.5,y=(i>>9)-255.5;
      const mag=1/(1-(s*x+c*y)/d), u=(c*x-s*y)*mag;
      const t=u+279.5, j=Math.floor(t),k=Math.floor(j/4);
      const frac=j-4*k===3?t-j:0;
      const scale=mag*Math.sqrt(1+(u/d)**2)*Q;
      if(k>=0&&k<140){g0[i]=k;a0[i]=round(scale*(1-frac));}
      if(frac>0&&k>=-1&&k<139){g1[i]=k+1;a1[i]=round(scale*frac);}
      cap=Math.max(cap,a0[i]+a1[i]);
    }
    ensure(cap>0&&cap<=2*Q);
    return geometry[id]={g0,g1,a0,a1,cap};
  }
  function integerRoot(x) {
    ensure(x>=0n);
    if(x===0n)return 0n;
    let u=x,v=(u+1n)/2n;
    while(v<u){u=v;v=(u+x/u)/2n;}
    return u;
  }
  const ceilingRoot=x=>x===0n?0n:integerRoot(x-1n)+1n;
  function mask(encoded) {
    const b=atob(encoded),p=new Uint8Array(N);
    ensure(b.length===2048);
    for(let i=0;i<N;i++){
      const j=((i>>11)<<7)+((i&511)>>2);
      p[i]=(b.charCodeAt(j>>3)>>(7-j%8))&1;
    }
    return p;
  }
  function reference(encoded) {
    const raw=atob(encoded),p=new Uint8Array(N);
    let cursor=0,n=0,shift=0,on=false;
    for(let i=0;i<raw.length;i++){
      const v=raw.charCodeAt(i);
      n+=(v&127)<<shift;
      if(v&128){shift+=7;continue;}
      ensure(cursor+n<=N);
      if(on)p.fill(1,cursor,cursor+n);
      cursor+=n;on=!on;shift=0;n=0;
    }
    ensure(!on&&shift===0);
    return p;
  }
  function receipt(v,name,p,id) {
    const z=ray(id);
    const {g0,g1,a0,a1,cap}=z;
    const w=v[name].weights[id]||Array(140).fill(0);
    const r=v.y[id].slice(), m=v.m[id];
    ensure(w.length===140&&w.every(k=>Number.isSafeInteger(k)&&Math.abs(k)<=32768));
    let good=new Float64Array(v[name].weights[id] ? N : 0), len=0;
    for(let i=0;i<N;i++){
      if(p[i]){r[g0[i]]-=a0[i];r[g1[i]]-=a1[i];}
      if(good.length){
        const h=(p[i]?-10:10)*(a0[i]*w[g0[i]]+a1[i]*w[g1[i]]);
        if(h>0)good[len++]=h;
      }
    }
    let sq=0n, sum=0n, wall=0n, norm=0n;
    for(let i=0;i<140;i++){
      const k=BigInt(w[i]),d=BigInt(r[i]);
      sum+=10n*k*d;sq+=k*k;wall+=k*BigInt(m[i]);norm+=d*d;
    }
    if(wall<0n)wall=-wall;
    const sorted=good.subarray(0,len).sort();
    const prefix=new Float64Array(len+1);
    for(let i=0;i<len;i++)prefix[i+1]=prefix[i]+sorted[len-i-1];
    ensure(Number.isSafeInteger(prefix[len]));
    const mag=Number(integerRoot(norm));
    function lower(pad){
      ensure(Number.isInteger(pad)&&pad>=0);
      const first=BigInt(10*Q*(550+pad)), drift=BigInt(10*Q*(545+pad));
      const b=ceilingRoot(sq*first*first), a=ceilingRoot(sq*drift*drift)+BigInt(Q)*wall;
      const need=Number(sum-(a<b?a:b));
      ensure(Number.isSafeInteger(need)&&need<=prefix[len]);
      let l=0,h=len;
      while(l<h){const mid=(l+h)>>1;if(prefix[mid]<need)l=mid+1;else h=mid;}
      const triangle=Math.max(0,Math.ceil((mag-Q*(550+pad))/cap));
      return Math.max(triangle,l);
    }
    const original=lower(0);
    if(original!==v[name].floor[id])throw new Error("Bound disagrees at "+angles[id]+" degrees");
    return {lower,original,observed:v.y[id].map(q=>q/Q),predicted:v.y[id].map((q,i)=>(q-r[i])/Q),residual:r.map(q=>q/Q)};
  }
  function batch(v,name) {
    const p=mask(v[name].bits[0]);
    return angles.map((theta,j)=>receipt(v,name,p,j));
  }
  return {angles,mask,reference,batch};
})();
