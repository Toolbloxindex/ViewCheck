// Exercise viewer state and rendered pixel buffers in Node. No browser.
"use strict";
const vm=require("node:vm"),fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const page=fs.readFileSync(path.join(__dirname,"..","ViewCheck.html"),"utf8");
const get=id=>page.match(new RegExp('<script id="'+id+'"[^>]*>([\\s\\S]*?)</script>'))[1];
const refs={},db=JSON.parse(get("data"));
let last;
const blank=()=>{};
const ctx={createImageData(w,h){return {width:w,height:h,data:new Uint8ClampedArray(4*w*h)};},
  putImageData(buf){last=buf;},beginPath:blank,arc:blank,stroke:blank,fill:blank,fillText:blank,moveTo:blank,lineTo:blank,setLineDash:blank};
function node(id){
  const n={id,attrs:{},textContent:"",value:"",focus:blank,scrollIntoView:blank,
    setAttribute(k,v){this.attrs[k]=v;},getContext(type){assert.equal(type,"2d");return ctx;},
    set innerHTML(t){this.html=t;for(const m of t.matchAll(/\bid="([^"]+)"/g))refs[m[1]]=node(m[1]);},
    get innerHTML(){return this.html||"";}};
  return n;
}
for(const m of page.split('<script id="data"')[0].matchAll(/\bid="([^"]+)"/g)){
  assert(!refs[m[1]],"repeated id "+m[1]);refs[m[1]]=node(m[1]);
}
refs.data=node("data");refs.data.textContent=get("data");
const env=vm.createContext({document:{getElementById(id){assert(refs[id],"missing "+id);return refs[id];}},atob});
vm.runInContext(get('proof'),env);
vm.runInContext(get('ui'),env);
const n=k=>refs[k],num=k=>Number(n(k).textContent.split(" ")[0].replaceAll(",",""));
let states=0;
function test(){
  const data=db.rows[n("part").value],r=data.views[n("start").value],m=r[n('method').value],ref=n("reference").value;
  assert.equal(num("floor"),m.after[2]);assert.equal(num("before"),m.before[2]);
  if(ref==="photo"&&data.flags.length)assert.equal(n("actual").textContent,"Invalid mask");
  else assert.equal(num("actual"),m.four[ref].errors);
  assert.equal(/ bad/.test(n("valid").className),ref==="photo"&&(data.flags.length>0||r.refs.photo.valid.includes(false)));
  assert(!/NaN|undefined|Infinity/.test(n("plot").innerHTML));
  assert.equal(last.data.length,640*640*4);assert(last.data[3]===255);
  states++;
}
test();
assert.equal(num('floor'),7074);
for(const key of Object.keys(db.rows)){
 n("open"+key).onclick();test();
 for(const start of db.starts)for(const model of ["neural","conventional"])for(const ref of ["ct","photo"]){
   n("start").value=String(start);n("method").value=model;n("reference").value=ref;n("method").onchange();test();
 }
}
for(const name of ["first","second","reset"]){n(name).onclick();test();}
for(let i=0;i<4;i++){n('mode'+i).onclick();test();}
for(let i=0;i<5;i++){n('view'+i).onclick();test();assert(n("angle").textContent.startsWith(db.angles[i]+"°"));}
let prior=num('floor');
for(let i=0;i<=300;i+=25){n('tolerance').value=String(i);n('tolerance').oninput();assert(num("floor")<=prior);prior=num('floor');}
n("proofBtn").onclick();assert(n("proofMsg").textContent.startsWith("Recomputed five"));
console.log(states,"control states, 13 tolerance steps, 4 image modes, HTML ids and pixels passed. Rendering not exercised.");
