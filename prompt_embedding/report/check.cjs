const path = require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(require.resolve('playwright',{paths:[__dirname,path.resolve(path.dirname(process.execPath),'../node_modules')]}));
(async()=>{
const base=path.resolve(__dirname,'..');
const out=path.join(base,'local','report');fs.mkdirSync(out,{recursive:true});
const browser=await chromium.launch({headless:true,executablePath:process.env.HEADLESS_BROWSER||undefined});
try{
const pg=await browser.newPage({offline:true,viewport:{width:1440,height:950}});
pg.setDefaultTimeout(5000);
const errors=[];pg.on('pageerror',e=>errors.push(e.message));pg.on('request',r=>{if(r.url().startsWith('http'))errors.push(r.url())});
// The optional legacy slide export is independent of the scrolling report (verify.cjs).
await pg.goto(pathToFileURL(path.join(out,'slides.html')).href);
await pg.waitForFunction(()=>[...document.querySelectorAll('figure img')].every(i=>i.complete&&i.naturalWidth>0),undefined,{timeout:8000});
await pg.emulateMedia({reducedMotion:'reduce'});
const capture=async name=>pg.screenshot({path:path.join(out,name+'.png')});
const audit=async tag=>{
 const check=await pg.evaluate(()=>{
  const rect=e=>e.getBoundingClientRect();
  const fail=[];
  const papers=[...document.querySelectorAll('.paper')];
  for(const [i,p] of papers.entries()){
   const con=p.querySelector('.take,.summaryline'),end=rect(p).bottom-rect(con).bottom;
   const h=p.querySelector('h2'),heading=h?rect(h).height/parseFloat(getComputedStyle(h).lineHeight):1;
   if(end<9||p.scrollHeight>p.clientHeight+2||p.scrollWidth>p.clientWidth+2||heading>1.05&&innerWidth>1000)fail.push([i+1,Math.round(end),p.scrollHeight-p.clientHeight,Math.round(heading)])
  }
  return {fail,width:document.documentElement.scrollWidth,screen:innerWidth,pages:papers.length,
  noCap:[...document.querySelectorAll('figure')].filter(f=>!f.querySelector('figcaption')).length,
  over:[...document.querySelectorAll('.paper *')].filter(t=>t.clientWidth>0&&t.scrollWidth>t.clientWidth+4&&!t.closest('.compact')).map(t=>[t.closest('section')?.id,t.nodeName,t.scrollWidth-t.clientWidth]).slice(0,5)}
 });
 console.log(tag,JSON.stringify(check));
 assert.equal(check.width,check.screen);assert.equal(check.noCap,0);assert.deepEqual(check.fail,[]);
};
await pg.setViewportSize({width:1440,height:900});await capture('first');
await pg.keyboard.press('ArrowRight');await capture('second');
await pg.click('#menu');await pg.click('[data-jump="14"]');await capture('fixed');
await pg.click('#reference');await capture('appendix');await pg.click('#expand');
await pg.click('#studies article:not([hidden]) img');await pg.click('#size');await pg.keyboard.press('Escape');
assert(await pg.locator('#appendix').isVisible());await pg.selectOption('#pick','compare');
const n=await pg.evaluate(()=>{
 const select=(name,v)=>{const s=document.getElementById(name);s.value=v;s.dispatchEvent(new Event('change'))};
 for(const a of ['dr','ips'])for(const b of [...document.getElementById('money').options]){
 select('est',a);select('money',b.value);
 if(document.querySelectorAll('#compareOut tr').length!==8)throw Error('missing policy');
 }
 select('pick','heat');
 let n=0;
 for(let a=0;a<25;a++)for(let b=a+1;b<25;b++){
 select('modelA',a);select('modelB',b);
 if(document.querySelectorAll('#pairOut tr').length!==5||/undefined|NaN/.test(document.getElementById('pairOut').textContent))throw Error('missing pair');
 n++;
 }
 select('modelA',7);select('modelB',11);return n;
});
assert.equal(n,300);
await pg.keyboard.press('Escape');assert(await pg.locator('#p-fixed').isVisible());
await pg.keyboard.press('f');await pg.waitForFunction(()=>!!document.fullscreenElement);
await pg.keyboard.press('ArrowRight');assert(await pg.locator('#p-training').isVisible());
await pg.keyboard.press('f');await pg.waitForFunction(()=>!document.fullscreenElement);
await pg.click('#reading');await audit('desktop');
await pg.setViewportSize({width:1280,height:720});await audit('laptop');
await pg.setViewportSize({width:390,height:844});await audit('mobile');
await pg.evaluate(()=>scrollTo(0,0));await capture('phone');
await pg.setViewportSize({width:1366,height:768});await pg.evaluate(()=>scrollTo(0,0));
await pg.click('#reading');
for(let i=0,count=await pg.locator(".sheet").count();i<count;i++){await pg.evaluate(i=>setPage(i),i);await capture('s'+(i+1))}
await pg.evaluate(()=>setPage(17));
await pg.click('#p-detection figure svg');await pg.locator('#zoomImage').evaluate(img=>img.decode());
await capture('zoom');await pg.keyboard.press('Escape');
await pg.evaluate(()=>{
 for(const r of records){
   refSelect(r.id);
   if(r.hidden||$('pick').value!==r.id||records.filter(a=>!a.hidden).length!==1)throw Error('broken appendix '+r.id);
 }
 if(all('#stage [data-ref]').some(a=>!records.find(r=>r.id===a.dataset.ref)))throw Error('broken reference');
});
await pg.emulateMedia({media:'print'});await audit('print');
await pg.pdf({path:path.join(base,'../Arena-Router-Report.pdf'),printBackground:true,preferCSSPageSize:true});
assert.equal(errors.length,0);console.log('All interactions checked,',n,'pairs, 20 budget views');
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
