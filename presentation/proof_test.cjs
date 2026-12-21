// Numeric verification in Node. No browser required.
"use strict";
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict"),path=require("node:path");
const page=fs.readFileSync(path.join(__dirname,"..","ViewCheck.html"),"utf8");
const data=JSON.parse(page.match(/<script id="data"[^>]*>(.*?)<\/script>/s)[1]);
const script=page.match(/<script id="proof">([\s\S]*?)<\/script>/)[1];
const v=vm.runInNewContext(script+";ViewProof",{atob});
let states=0, checks=0, strict=0;
assert.equal(Object.keys(data.rows).length,14);
for(const [part,z] of Object.entries(data.rows)){
  assert.equal(Object.keys(z.views).length,4);
  for(const [b,r] of Object.entries(z.views)){
    for(const name of ["neural","conventional"]){
      const f=r[name];
      const proofs=v.batch(r,name);
      for(const row of proofs){
        checks++;
        let prior=row.original;
        if(prior>0) strict++;
        for(let d=0;d<=300;d+=25){
          const q=row.lower(d);
          assert(q<=prior&&q>=0); prior=q;
        }
      }
      for(const ref of ["ct","photo"]){
        const t=v.reference(r.masks[ref]);
        assert.equal(t.reduce((a,b)=>a+b,0),r.refs[ref].count);
        for(let j=0;j<2;j++){
          const p=v.mask(f.bits[j]);
          const score=f[j===0?"four":"five"][ref];
          let diff=0, mass=0;
          for(let i=0;i<t.length;i++){diff+=p[i]^t[i];mass+=p[i]+t[i];}
          assert.equal(diff,score.errors,part+" "+b+" "+name+" "+ref);
          assert(Math.abs(1-diff/Math.max(1,mass)-score.dice)<1e-14);
          states++;
        }
      }
      assert.equal(Math.max(...proofs.map(e=>e.original)),f.after[2]);
    }
  }
}
assert.equal(checks,560);assert.equal(strict,235);assert.equal(states,448);
console.log("Passed",checks,"view bounds,",strict,"positive,",states,"mask and Dice comparisons, 13 tolerances.");
