// Original 2026-12-28 exploratory SGD pilot, with the fixture in pilot-korean.txt.
// Run from the repository root: node pilot.cjs
const fs=require('node:fs')
const run=(corpus,results,data)=>{
let src=corpus.split('ROWS = [')[1].split(']')[0].match(/"[^"]+"/g).map(s=>JSON.parse(s).split('/'))
let train=src.flatMap((a,i)=>i%3?[]:a.flatMap(s=>['','문의드려요. ','확인 부탁드립니다. '].map(p=>[p+s,i/3])))
let rows=data.split('\n').flatMap((line,i)=>line.split('|').map((s,j)=>({i,s:j===1?s.slice(1):s,y:j===1?+s[0]:5,g:j===1?3:j===2?4:i%3})))
let norm=s=>s.normalize('NFKC').replace(/[\s\p{P}]/gu,'')
let seen=new Set([...src.flat(),...train.map(x=>x[0])].map(norm))
for(let r of rows){if(seen.has(norm(r.s)))throw Error(r.s);seen.add(norm(r.s))}
let df=new Map()
function grams(s){let m=new Map();for(let i=0;i<s.length;i++)for(let j=1;j<=3&&i+j<=s.length;j++){let k=s.slice(i,i+j);m.set(k,(m.get(k)||0)+1)}return m}
for(let [s] of train)for(let k of grams(s).keys())df.set(k,(df.get(k)||0)+1)
let w=new Map([...df.keys()].map(k=>[k,new Float64Array(6)])),b=new Float64Array(6)
function vec(s){let a=[...grams(s)].filter(([k])=>df.has(k)).map(([k,v])=>[w.get(k),v*(1+Math.log((1+train.length)/(1+df.get(k))))]);let n=Math.hypot(...a.map(x=>x[1]));return a.map(([u,v])=>[u,v/n])}
function prob(a){let z=b.slice();for(let [u,v] of a)for(let j=0;j<6;j++)z[j]+=u[j]*v;let p=z.map(Math.exp),n=p.reduce((x,y)=>x+y);return p.map(x=>x/n)}
let X=train.map(([s,y])=>[vec(s),y])
for(let epoch=0;epoch<160;epoch++){
let lr=.17/(1+epoch/25)
for(let u of w.values())for(let j=0;j<6;j++)u[j]*=1-lr*.2
for(let i=0;i<X.length;i++){let [a,y]=X[(i*37+epoch)%X.length],p=prob(a)
for(let j=0;j<6;j++){let d=lr*((j===y?1:0)-p[j]);b[j]+=d;for(let [u,v] of a)u[j]+=d*v}}
}
for(let r of rows){let p=prob(vec(r.s));r.score=Math.max(...p);r.raw=p.indexOf(r.score)}
let dev=rows.slice(0,18),test=rows.slice(18),auto=(r,t)=>r.raw!==5&&r.score>=t,review=(rs,t)=>rs.filter(r=>!auto(r,t)).length/rs.length
let stats=[.1,.2,.3,.5].map(goal=>{
let t=[0,...dev.map(r=>r.score+Number.EPSILON)].sort((x,y)=>Math.abs(review(dev,x)-goal)-Math.abs(review(dev,y)-goal)||x-y)[0]
let misses=[0,1,2,3,4].map(g=>test.filter(r=>r.g===g&&auto(r,t)).length)
return {goal,t,val:review(dev,t),actual:review(test,t),misses,wrong:test.filter(r=>r.g===3&&auto(r,t)&&r.raw!==r.y).length,fail:test.filter(r=>r.g<3&&auto(r,t)).map(r=>r.s)}
})
let ex=JSON.parse(results).examples
return {train:train.length,old:[ex.length,ex.filter(r=>r.policy===r.target).length,ex.filter(r=>r.target==='review'&&r.policy!=='review').length],stats}
}
console.log(JSON.stringify(run(fs.readFileSync('corpus.py','utf8'),fs.readFileSync('results.json','utf8'),fs.readFileSync('pilot-korean.txt','utf8').trim().replace(/\r\n/g,'\n')),null,2))
