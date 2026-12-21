"use strict";
(() => {
const $=id=>document.getElementById(id);
const DB=JSON.parse($("data").textContent);
const names=Object.keys(DB.rows);
const fmt=n=>n.toLocaleString("en-US");
const pct=x=>(100*x).toFixed(1)+"%";
const write=(k,t)=>{$(k).textContent=t;};
const selected=()=>({k:$("part").value,angle:$("start").value,model:$("method").value,ref:$("reference").value});
let mode=1,angle=4,curr=null;
function valid(b,msg) {if(!b)throw Error(msg);}
$("part").innerHTML=names.map(k=>'<option value="'+k+'">Part '+k.toUpperCase()+'</option>').join("");
$("start").innerHTML=DB.starts.map(k=>'<option value="'+k+'">'+k+'°</option>').join("");
write("digest",DB.sha);
function display() {
  const {p,five,t,flags,ref,k,v,model}=curr;
  const canvas=$("field"),g=canvas.getContext("2d");
  const frame=g.createImageData(640,640),a=frame.data;
  const center=319.5;
  for(let y=0;y<640;y++)for(let x=0;x<640;x++){
    const i=4*(y*640+x),dx=x-center,dy=y-center;
    const r2=dx*dx+dy*dy;
    const j=(y-64)*512+x-64;
    let c;
    if(r2>235.13**2){c=(x%40===0||y%40===0)?[28,54,67]:[14,38,52];}
    else if(mode===1){
      c=t[j]?(p[j]?[227,242,241]:[41,214,190]):(p[j]?[255,141,81]:[43,72,86]);
    }else{
      const voidPixel=mode===0?p[j]:mode===2?five[j]:t[j];
      c=voidPixel?[221,248,241]:[43,72,86];
    }
    a[i]=c[0];a[i+1]=c[1];a[i+2]=c[2];a[i+3]=255;
  }
  g.putImageData(frame,0,0);
  function circle(x,y,r,stroke,fill){
    g.beginPath();g.arc(x,y,r,0,2*Math.PI);
    if(fill){g.fillStyle=fill;g.fill();}
    g.strokeStyle=stroke;g.stroke();
  }
  g.lineWidth=1.5;
  circle(320,320,235.2,"#7da0aa");
  g.setLineDash([3,5]);circle(320,320,263,"#44707f");g.setLineDash([]);
  g.font="600 17px system-ui";g.textBaseline="middle";g.textAlign="center";
  DB.angles.forEach((value,i)=>{
    const th=value*Math.PI/180;
    const x=-Math.sin(th),y=-Math.cos(th);
    const color=i===angle?"#80f5d6":i===4?"#fabb66":"#a6c4ce";
    g.lineWidth=i===angle?3:1.6;
    g.beginPath();g.moveTo(320+238*x,320+238*y);g.lineTo(320+261*x,320+261*y);
    g.strokeStyle=color;g.stroke();
    circle(320+263*x,320+263*y,i===angle?7:4,color,color);
    g.fillStyle=color;
    g.fillText(value+"°",320+293*x,320+293*y);
  });
  const title=["Four-view forecast","Disagreements","Five-view reconstruction","Reference mask"][mode];
  const which=ref==="ct"?"CT":"optical";
  const issue=ref==="photo"&&flags.length>0;
  let description;
  if(issue&&mode!==0&&mode!==2){
    description="The optical extractor returned no holes for this disc. The empty mask is retained to expose that failure.";
  }else if(mode===1){
    description="Compared with the "+which+" mask after prediction. The proof gives a count and cannot localize the errors.";
  }else if(mode===3){
    description=ref==="ct"?"Holes extracted from the complete CT reconstruction.":"Holes extracted from the registered optical photograph.";
  }else{
    description=(mode===0?"Four inputs only. ":"Separate reconstruction with the extra view. ")+(issue?"Optical overlap is unavailable.":"Dice against the "+which+" mask is "+pct(v[model][mode===0?"four":"five"][ref].dice)+".");
  }
  canvas.setAttribute("aria-label",k.toUpperCase()+" · "+title+". "+description);
  write("caption",description);
  const items=mode===1?[["#e3f2f1","Agreed hole"],["#29d6be","Missed"],["#ff8d51","Added"]]:[["#ddf8f1","Hole"],["#395d70","Material"]];
  $("legend").innerHTML=items.map(([color,text])=>'<span><i style="background:'+color+'"></i>'+text+'</span>').join("");
  for(let i=0;i<4;i++)$("mode"+i).setAttribute("aria-pressed",String(mode===i));
}
function detector(){
  const {proof}=curr;
  const q=proof[angle],max=Math.max(...q.observed,...q.predicted,100),min=Math.min(0,...q.observed,...q.predicted);
  const y=v=>9+(max-v)*95/(max-min);
  const path=a=>a.map((v,i)=>(i?"L":"M")+(39+i*434/139).toFixed(2)+" "+y(v).toFixed(2)).join("");
  const lines=[0,.5,1].map(f=>{
    const v=f*max;
    return '<path d="M37 '+y(v)+'H474" stroke="#d7e4e3"/><text x="32" y="'+(y(v)+4)+'" text-anchor="end">'+Math.round(v)+'</text>';
  }).join("");
  $("plot").innerHTML='<g font-size="11" fill="#627980" font-family="system-ui">'+lines+'<text x="38" y="122">1</text><text x="225" y="122">Detector group</text><text x="473" y="122" text-anchor="end">140</text></g><path fill="none" stroke="#007b73" stroke-width="2.4" d="'+path(q.observed)+'"/><path fill="none" stroke="#b54c16" stroke-dasharray="4 3" stroke-width="1.8" d="'+path(q.predicted)+'"/>';
  write("angle",DB.angles[angle]+"° relative");
  $("plot").setAttribute("aria-label","Projection at "+DB.angles[angle]+" degrees. Largest absolute residual "+fmt(Math.round(Math.max(...q.residual.map(Math.abs))))+" pixels of area.");
}
function bounds(){
  const {v,model,ref,flags,proof}=curr;
  const pad=Number($("tolerance").value);
  const rows=proof.map(a=>a.lower(pad));
  const before=Math.max(...rows.slice(0,4)),after=Math.max(...rows);
  const w=v[model], fail=ref==="photo"&&flags.length>0;
  const err=w.four[ref].errors;
  const inRange=v.refs[ref].rows.every(([a,b])=>a<=550+pad&&b<=545+pad);
  write("floor",fmt(after));
  write("meaning",after?"pixels must change if the model holds.":"No error is forced by this test.");
  write("fraction",fail||!inRange?"This reference cannot validate the bound under these settings.":after?pct(after/Math.max(1,err))+" of the observed disagreement count. The count applies to the four-view prediction.":"A zero floor cannot establish that the image is correct.");
  write("actual",fail?"Invalid mask":fmt(err)+" px");
  write("before",fmt(before)+" px");
  $("valid").className="status"+(fail||!inRange?" bad":"");
  write("valid",fail?"Optical extraction failed. The reference mask is empty.":!inRange?"The selected reference exceeds at least one error limit.":"This reference fits all five rows. Physical accuracy remains conditional.");
  $("rail").innerHTML=rows.map((n,i)=>'<button aria-pressed="'+(i===angle)+'" id="view'+i+'" title="'+(i===4?'Extra measurement':'Input measurement')+'">'+DB.angles[i]+'°<span>'+fmt(n)+'</span></button>').join("");
  for(let i=0;i<5;i++)$("view"+i).onclick=()=>{angle=i;bounds();display();$("view"+i).focus();};
  write("tolLabel","+"+pad);
  write("modelHint","Limits "+(550+pad)+" and "+(545+pad)+". "+(pad===0?"These were fixed before testing.":"This sensitivity check keeps the original directions."));
  write("proofMsg",pad?"Reusing the five locked projection contrasts.":"All five stored bounds match the local calculation.");
  detector();
}
function matrix(){
  const {model,k}=curr;
  write("tableMethod",model==="neural"?"Neural + SIRT":"Binary TV");
  $("rows").innerHTML=names.map(key=>{
    const f=DB.results[model].by_object[key];
    const bad=DB.rows[key].flags.length>0;
    const valid=Object.values(DB.rows[key].views).filter(t=>t.refs.photo.valid.every(Boolean)).length;
    const attention=bad||valid<4;
    return '<tr class="'+(key===k?'active':'')+'"><td><button id="open'+key+'" aria-pressed="'+(key===k)+'">'+key.toUpperCase()+'</button></td><td>'+pct(f.dice_ct)+'</td><td>'+pct(f.five_ct)+'</td><td>'+pct(f.before)+'</td><td>'+pct(f.after)+'</td><td class="bar"><i style="width:'+Math.min(100,f.after*250)+'%"></i></td><td class="'+(attention?'alert':'')+'">'+(bad?'Empty mask':valid+'/4 starts')+'</td></tr>';
  }).join("");
  for(const key of names)$("open"+key).onclick=()=>{setCase(key,$("start").value,$("reference").value);};
}
function loadCase(){
  const state=selected();
  const part=DB.rows[state.k];
  const v=part.views[state.angle];
  const q=v[state.model];
  curr={...state,v,flags:part.flags,p:ViewProof.mask(q.bits[0]),five:ViewProof.mask(q.bits[1]),t:ViewProof.reference(v.masks[state.ref]),proof:ViewProof.batch(v,state.model)};
  write("specimen",state.k.toUpperCase()+" · "+state.angle+"° start");
  write("index","512 × 512");
  display();bounds();matrix();
}
function render(){
  try{loadCase();}
  catch(e){
    curr=null;
    write("floor","—");write("meaning","Cannot verify this case.");
    write("proofMsg",e.message);
    $("valid").className="status bad";
    write("valid","Check the package with witness/verify.py.");
    throw e;
  }
}
function setCase(k,b,r){
  $("part").value=k;$("start").value=String(b);$("reference").value=r;
  $("tolerance").value="0";angle=4;mode=1;
  render();$("part").focus();$("part").scrollIntoView({block:"start"});
}
for(let i=0;i<4;i++)$("mode"+i).onclick=()=>{mode=i;display();};
for(const id of ["part","start","method","reference"])$(id).onchange=render;
$("tolerance").oninput=bounds;
$("first").onclick=()=>setCase("01a",90,"photo");
$("second").onclick=()=>setCase("05a",90,"photo");
$("reset").onclick=()=>{$("method").value="neural";setCase("04a",0,"ct");};
$("proofBtn").onclick=()=>{render();write("proofMsg","Recomputed five bounds from the saved contrasts. The locked counts agree.");};
$("part").value="04a";$("method").value="neural";$("start").value="0";$("reference").value="ct";$("tolerance").value="0";
render();
})();
