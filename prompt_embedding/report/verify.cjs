const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(require.resolve('playwright',{paths:[__dirname,path.resolve(path.dirname(process.execPath),'../node_modules')]}));
(async()=>{
 const out=path.resolve(__dirname,'../local/report');fs.mkdirSync(out,{recursive:true});
 const browser=await chromium.launch({headless:true,executablePath:process.env.HEADLESS_BROWSER||undefined});
 try{
 const pg=await browser.newPage({offline:true,viewport:{width:1440,height:900}});
 pg.setDefaultTimeout(8000);
 const errors=[];pg.on('pageerror',e=>errors.push(e.message));pg.on('request',r=>{if(r.url().startsWith('http'))errors.push(r.url())});
 await pg.goto(pathToFileURL(path.resolve(__dirname,'../../Arena-Router-Report.html')).href);
 await pg.waitForFunction(()=>[...document.querySelectorAll('figure img')].every(i=>i.complete&&i.naturalWidth>0));
 const snap=async name=>pg.screenshot({path:path.join(out,'r_'+name+'.png')});
 const goto=async sel=>{await pg.evaluate(s=>document.querySelector(s).scrollIntoView({block:'start'}),sel);await pg.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))))};
 const audit=async(width,height)=>{
  await pg.setViewportSize({width,height});await goto('#overview');await pg.evaluate(()=>document.fonts.ready);
  const data=await pg.evaluate(()=>{
   const all=s=>[...document.querySelectorAll(s)];
   const tables=all('.tablewrap').filter(el=>el.scrollWidth>el.clientWidth+2).map(el=>[el.closest('article')?.id,el.querySelector('caption span')?.textContent,el.scrollWidth-el.clientWidth]);
   const errors=[];
   if(document.documentElement.scrollWidth>innerWidth)errors.push('page overflow');
   for(const el of all('.topic>.tablewrap,.loss-demo>.tablewrap')){
    if(el.scrollWidth>el.clientWidth+2)errors.push('wide table in '+el.closest('.topic').id);
   }
   if(all('.topic').some(t=>t.querySelectorAll(':scope > .decision').length!==1||t.querySelectorAll(':scope > .decision p').length!==2))errors.push('decisions');
   if(all('article.study').length!==39||all('article .stage-C').length!==39||all('.topic').length!==25)errors.push('studies');
   for(const a of all('article.study')){
     const seq=[...a.querySelectorAll('.minilabel')];
     if(seq.map(el=>el.textContent).join('/')!=='研究目的/设定与方法/主要结果/选择与依据'||!a.closest('.topic details.extra'))errors.push(a.id);
   }
   if(all('figure img').length!==18||all('table caption').length!==95||all('.mathblock[id]').length!==90||all('details.worked').length!==12||all('.mathref').length!==23||all('details .mathblock[id],.katex-error,details .eq').length>0)errors.push('exhibits');
   const overview=document.querySelector('#votes');
   if(!overview.querySelector('#eq-win')||!overview.querySelector('#eq-upgrade')||!overview.textContent.includes('升级收益'))errors.push('preference to routing');
   if(document.querySelector('#eq-observed,#record-passrate,#record-duel')||/历史胜率|实测胜率|63\.04%|72\.17%|2,440 票|通过率|直接命中/.test(document.querySelector('main').textContent))errors.push('off-topic content');
   if(all('main > .chapter,main > #findings').map(el=>el.id).join(',')!=='data,predict,routing,unrestricted,findings,simulation,pairs')errors.push('conclusion placement');
   if(all('nav > a,nav .toplink').map(el=>el.hash.slice(1)).join(',')!=='overview,data,predict,routing,unrestricted,findings,simulation,pairs,definitions,reference')errors.push('outline order');
   if(!document.querySelector('#power h3 span').textContent.startsWith('A.1')||!document.querySelector('#theory h3 span').textContent.startsWith('B.1'))errors.push('appendices');
   if(all('#rates tbody tr').length!==4||document.querySelector('#rates .tablewrap').scrollWidth>document.querySelector('#rates .tablewrap').clientWidth+2)errors.push('worked example');
   if(all('.research-questions a').map(el=>el.hash).join(',')!=='#learning,#topmodel,#quota'||all('#findings h4').length!==3||all('.experiment-heading').length!==3)errors.push('narrative navigation');
   if(all('#families > h4').length!==3||all('#families > .tablewrap').length!==4||document.querySelector('#calibration,#axes,#scalar,#matching')||!document.querySelector('#future'))errors.push('methods');
   const scores=document.querySelector('#scoring');
   if(!scores||!scores.querySelector('#eq-winnerprob')||!scores.querySelector('#eq-e1')||!scores.querySelector('#eq-accuracy')||!scores.querySelector('#eq-metricdiff')||!(scores.compareDocumentPosition(document.querySelector('#labels'))&Node.DOCUMENT_POSITION_FOLLOWING))errors.push('metric order');
   if(!document.querySelector('#labels th a[href="#scoring"]')||!document.querySelector('#learning #eq-aggregation')||!document.querySelector('#evaluation #eq-opegain')||!document.querySelector('#quota #eq-quotaCov')||!document.querySelector('#topmodel #eq-selectionFit')||!document.querySelector('#topmodel #eq-tenScore')||all('#topk tbody tr').length!==10||!document.querySelector('#topk-plot img'))errors.push('metric links');
   if(!document.querySelector('#eq-gain annotation').textContent.includes('0.6693-0.6561'))errors.push('comparison');
   if(all('main .mathblock').some(el=>!el.querySelector('.katex-display math annotation')))errors.push('tex');
   const wide=all('.mathbody').filter(el=>el.clientWidth>0&&el.scrollWidth>el.clientWidth+2).map(el=>[el.closest('.mathblock').id||el.closest('section').id,el.scrollWidth-el.clientWidth]);
   if(wide.length)errors.push(wide);
   if(!document.fonts.check('18px KaTeX_Main')||!document.fonts.check('18px KaTeX_Math'))errors.push('fonts');
   if(all('a[href^="#"]').some(a=>!document.getElementById(a.hash.slice(1))))errors.push('links');
   if(all('[id]').length!==new Set(all('[id]').map(el=>el.id)).size)errors.push('duplicate id');
   if(all('.chapter,article,figure,p,.mathblock').some(t=>!t.closest('details:not([open])')&&!t.clientHeight))errors.push('hidden content');
   if(all('main figure').some(t=>!t.querySelector('figcaption')))errors.push('captions');
   if(all('p,h2,h3,h4,dd,.mathblock').some(t=>t.scrollWidth>t.clientWidth+2))errors.push('overlong paragraph');
   return {errors,tables,columns:document.querySelector('main').clientWidth,figures:all('figure').length,contentHeight:document.body.scrollHeight,summary:all('summary').length};
  });
  console.log(width,JSON.stringify({...data,tables:width<760?data.tables.length:data.tables}));
  if(data.errors.length)errors.push([width,data.errors]);
  await snap('first'+width);
 };
 await audit(1440,900);
 assert.equal(await pg.locator('details[open]').count(),0);
 assert.equal(await pg.locator('.mathblock[id]:visible').count(),90);
 assert.equal(await pg.locator('details.worked .example-body:visible').count(),0);
 for(const a of ['learning','topmodel','quota']){
  await pg.click('.research-questions [href="#'+a+'"]');
  await pg.waitForFunction(id=>document.querySelector('nav a.active')?.hash==='#'+id,a);
  await goto('#overview');
 }
 await pg.locator('#rates details.worked summary').click();
 assert(await pg.locator('#rates table').isVisible());
 assert((await pg.locator('#rates .worked').textContent()).includes('3.875'));
 await pg.locator('#rates details.worked summary').click();
 await goto('#votes');await snap('preference');
 await pg.click('nav [href="#findings"]');await goto('#findings');await snap('findings');
 await pg.click('#findings a[href="#simulation"]');
 await pg.waitForFunction(()=>document.querySelector('nav a.active')?.hash==='#simulation');
 await goto('#simulation');await snap('appendix');
 await goto('#labels');await snap('labelDesigns');
 assert.deepEqual(await pg.locator('#labels > .tablewrap tbody tr').evaluateAll(rows=>rows.map(r=>[...r.cells].slice(1).map(td=>td.textContent.trim()))),[['52','0.645025'],['104','0.643607'],['416','0.641246']]);
 assert(await pg.locator('#labels > #eq-labels-vote').isVisible());
 assert(await pg.locator('#labels > #eq-labels-fit').isVisible());
 assert((await pg.locator('#labels > p').allTextContents()).join('').includes('L-BFGS-B'));
 await goto('#eq-labels-vote');await snap('labelObjective');
 await pg.click('#labels .worked summary');
 await goto('#labels .worked');await snap('labelExample');
 for (const x of ['58.38','58.86','59.37','57.86'])assert((await pg.locator('#labels .worked').textContent()).includes(x));
 await pg.click('#labels .worked summary');
 await pg.click('#labels th a[href="#scoring"]');await pg.waitForFunction(()=>document.querySelector('nav a.active')?.hash==='#scoring');await goto('#scoring');await snap('scoring');
 await pg.click('nav [href="#rates"]');await goto('#rates');await snap('rates');
 await pg.click('#scoring details.worked summary');await goto('#loss-example');await snap('lab');
 for(const v of [1,20,50,51,80,99]){
   await pg.locator('#loss-p').evaluate((el,v)=>{el.value=v;el.dispatchEvent(new Event('input'))},v);
   assert((await pg.locator('#loss-avg').innerText()).endsWith(((-Math.log(v/100)-Math.log(0.4))/2).toFixed(3)));
   assert.equal(await pg.locator('#winner-a').innerText(),(v/100).toFixed(2));
   assert.equal(await pg.locator('#num-mean').innerText(),((-Math.log(v/100)-Math.log(.4))/2).toFixed(4));
   assert((await pg.locator('#hit-avg').innerText()).endsWith(v>50?'50%':'0%'));
 }
 await pg.click('#loss-reset');assert.equal(await pg.locator('#loss-p').inputValue(),'80');await pg.click('#scoring details.worked summary');
 for (const k of [1,2,3]){
  await pg.click('.local-links a[href="#study-'+k+'"]');
  await pg.waitForFunction(id=>location.hash==='#'+id&&document.getElementById(id).getBoundingClientRect().top>=54&&document.getElementById(id).getBoundingClientRect().top<180,'study-'+k);
 }
 await pg.click('nav [href="#definitions"]');await goto('#definitions');await snap('terms');
 assert.equal(await pg.locator('#definitions dt a').count(),58);
 for (const keyword of ['Log loss','覆盖率','κ','必要性','配对','DR','检出门槛','互补性','Ranking loss','Accuracy','Power','Policy Value']){
  await pg.fill('#term-query',keyword);
  const matches=await pg.locator('#definitions dt:visible').count();
  assert(matches>0&&matches<58,keyword);
 }
 await pg.fill('#term-query','zz_no_match');
 assert.equal(await pg.locator('#definitions dt:visible').count(),0);
 await pg.click('#term-clear');
 assert.equal(await pg.locator('#definitions dt:visible').count(),58);
 for(const id of ['rankcorr','pointci','ipsweight','trainreward','threshold','distinct','wavese']){
  assert(await pg.locator('#eq-'+id+' .katex-display').isVisible(),id);
 }
 await pg.locator('#definitions [href="#ope"]').first().click();
 await pg.waitForFunction(()=>document.querySelector('nav a.active').hash==='#ope');
 await pg.click('nav [href="#routing"]');await pg.waitForSelector('nav [href="#quota"]',{state:'visible'});
 await pg.click('nav [href="#quota"]');await pg.waitForFunction(()=>document.querySelector('nav a.active').hash==='#quota');
 await snap('quota');
 for(const [name,sel] of Object.entries({study2:'#study-2',study3:'#study-3',pick:'#choice',evidence:'#evidence',competition:'#eq-powerstats',predict:'#learning',results:'#quota figure:not(.demo)',bt:'#prediction',plot:'#eq-e17',obj:'#eq-rank',sample:'#eq-e21',theory:'#eq-e23',dimen:'#dimensions',end:'#findings',paper:'#learning',list:'#data',policy:'#features',power:'#power',actual:'#ope',judge:'#families',top:'#topmodel',cost:'#loss'})){
   await goto(sel);await snap(name);
 }
 await pg.locator('#quota img').click();assert(await pg.locator('#zoom').isVisible());
 await pg.click('#size');await pg.keyboard.press('Escape');
 await pg.click('#extras');assert.equal(await pg.locator('.extra:not([open])').count(),0);
 await audit(1440,900);await audit(360,800);await audit(1440,900);await goto('#quota .addenda');await snap('extra');
 await pg.click('#extras');assert.equal(await pg.locator('.extra[open]').count(),0);
 await pg.click('#sources summary');await pg.click('a[href="#record-learning"]');
 await pg.waitForSelector('#record-learning',{state:'visible'});
 await pg.click('#features summary');assert(await pg.locator('#compareOut').isVisible());
 await pg.locator('#heat summary').click();assert(await pg.locator('#pairtool').isVisible());
 const pairs=await pg.evaluate(()=>{
 const choose=(id,v)=>{const s=document.getElementById(id);s.value=v;s.dispatchEvent(new Event('change'))};
 for(const a of ['dr','ips'])for(const b of [...document.getElementById('money').options]){
  choose('est',a);choose('money',b.value);
  if(document.querySelectorAll('#compareOut tr').length!==8||/NaN|undefined/.test(document.querySelector('#compareOut').textContent))throw Error('missing policy');
 }
 let n=0;
 for(let a=0;a<25;a++)for(let b=a+1;b<25;b++){
 choose('modelA',a);choose('modelB',b);
 if(document.querySelectorAll('#pairOut tr').length!==5||/undefined|NaN/.test(document.getElementById('pairOut').textContent))throw Error('missing pair');
 n++;
 }return n;
 });
 assert.equal(pairs,300);
 await pg.click('#extras');await pg.click('#extras');
 for(const [w,h] of [[1280,800],[1100,740],[980,850],[360,800],[390,844]])await audit(w,h);
 await goto('#eq-labels-fit');await snap('mobileLabelFit');
 await goto('#eq-powerstats');await snap('mobilePowerMath');await goto('#dimensions');await snap('mobileDimensions');await goto('#ope>.tablewrap');await snap('mobileOpe');
 await goto('#scoring');await snap('scoringMobile');await goto('#rates');await snap('ratesMobile');await goto('#prediction');await snap('mobileMath');await goto('#quota');await snap('mobileQuota');
 await pg.click('#menu');await pg.click('nav a[href="#power"]');assert(!await pg.locator('#outline').isVisible());
 await goto('#power');await snap('mobile');
 assert.deepEqual(errors,[]);console.log('Offline report, navigation and tables passed');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
