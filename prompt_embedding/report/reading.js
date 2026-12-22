const menu=$('menu'), rail=$('outline'), chapters=all('nav a'), anchors=chapters.map(a=>$(a.hash.slice(1)));
let last=-1, queued=false;
function outline(open){
 document.body.classList.toggle('open',open);
 menu.setAttribute('aria-expanded',String(open));
 if(open)showActive();
}
function showActive(){
 const a=chapters[last];if(!a||!rail.clientHeight)return;
 const b=a.getBoundingClientRect(),z=rail.getBoundingClientRect();
 if(b.top<z.top+15||b.bottom>z.bottom-18)rail.scrollTop+=b.top-z.top-rail.clientHeight*.39;
}
menu.onclick=()=>outline(!document.body.classList.contains('open'));
$('shade').onclick=()=>outline(false);
chapters.forEach(a=>a.addEventListener('click',()=>outline(false)));
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&document.body.classList.contains('open'))outline(false)});
function scrollUpdate(){
 queued=false;
 const line=Math.min(160,innerHeight*.24);
 let index=0;
 for(let i=0;i<anchors.length;i++)if(anchors[i].getBoundingClientRect().top<=line)index=i;
 $('progress').style.transform='scaleX('+Math.max(0,Math.min(1,scrollY/Math.max(1,document.documentElement.scrollHeight-innerHeight)))+')';
 if(index===last)return;last=index;
 const link=chapters[index],group=link.closest('.navgroup');
 chapters.forEach(a=>{a.classList.toggle('active',a===link);if(a===link)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current')});
 all('.navgroup').forEach(g=>g.classList.toggle('current',g===group));
 $('place').textContent=group?group.querySelector('.toplink').lastChild.textContent:link.textContent;
 showActive();
}
function schedule(){if(!queued){queued=true;requestAnimationFrame(scrollUpdate)}}
addEventListener('scroll',schedule,{passive:true});
addEventListener('resize',()=>{if(innerWidth>1050)outline(false);schedule()});
const extras=all('details.extra');
function sync(){ $('extras').textContent=extras.every(e=>e.open)?'收起补充细节':'展开全部细节';schedule()}
extras.forEach(e=>e.addEventListener('toggle',sync));
$('extras').onclick=()=>{
 const next=extras.some(d=>!d.open);
 const target=all('main h1,main h2,main h3,main h4,main p,main figure,main summary').filter(t=>!t.closest('.addenda')&&t.getBoundingClientRect().top<=110&&t.getClientRects().length).pop();
 const y=target?.getBoundingClientRect().top;
 extras.forEach(d=>d.open=next);
 if(target)scrollBy(0,target.getBoundingClientRect().top-y);
 sync();
};
let saved=null;
addEventListener('beforeprint',()=>{if(!saved)saved=extras.map(d=>d.open);extras.forEach(d=>d.open=true)});
addEventListener('afterprint',()=>{if(saved)extras.forEach((d,i)=>d.open=saved[i]);saved=null;sync()});
$('print').onclick=()=>window.print();
function lossExample(){
 const value=+$('loss-p').value,p=value/100,first=-Math.log(p),second=-Math.log(.4),hit=+(value>50);
 $('loss-pct').textContent=$('prob-a').textContent=value+'%';
 $('hit-a').textContent=hit?'对':'错';
 $('winner-a').textContent=p.toFixed(2);
 $('num-first').textContent=first.toFixed(4);
 $('num-mean').textContent=((first+second)/2).toFixed(4);
 $('loss-a').textContent=first.toFixed(3);
 $('hit-avg').textContent=(50*hit)+'%';
 $('loss-avg').textContent=((first+second)/2).toFixed(3);
}
$('loss-p').addEventListener('input',lossExample);
$('loss-reset').onclick=()=>{$('loss-p').value=80;lossExample()};
lossExample();
function linkToRecord(){
 const anchor=$(location.hash.slice(1));
 if(!anchor)return;
 const parent=anchor.closest('details');
 if(parent){
  parent.open=true;
  requestAnimationFrame(()=>anchor.scrollIntoView({block:'start'}));
 }
}
addEventListener('hashchange',linkToRecord);
linkToRecord();
scrollUpdate();
function setupTermSearch(){
 const input=$('term-query'),clear=$('term-clear'),counter=$('term-count');
 const norm=s=>s.normalize('NFKC').toLowerCase().replace(/[\s‐‑–-]/g,'');
 const groups=all('#definitions .terms').map(dl=>({
  dl,heading:dl.previousElementSibling,
  items:[...dl.children].map(row=>[row,norm(row.textContent)])
 }));
 const total=groups.reduce((n,g)=>n+g.items.length,0);
 function filter(raw){
  const q=norm(raw);
  let count=0;
  for(const {dl,heading,items} of groups){
   let hits=0;
   for(const [row,doc] of items){
    row.hidden=!!q&&!doc.includes(q);
    if(!row.hidden)hits++;
   }
   dl.hidden=heading.hidden=!hits;
   count+=hits;
  }
  counter.textContent=count?(q?count+' / '+total+' 项':'共 '+total+' 项'):'无匹配项';
  schedule();
 }
 input.addEventListener('input',()=>filter(input.value));
 clear.addEventListener('click',()=>{input.value='';filter('');input.focus()});
 addEventListener('beforeprint',()=>filter(''));
 addEventListener('afterprint',()=>filter(input.value));
 function reveal(){
  if(location.hash==='#term-ci'&&$('term-ci').hidden){
   input.value='';filter('');
   requestAnimationFrame(()=>$('term-ci').scrollIntoView({block:'start'}));
  }
 }
 addEventListener('hashchange',reveal);
 filter(input.value);reveal();
}
setupTermSearch();
