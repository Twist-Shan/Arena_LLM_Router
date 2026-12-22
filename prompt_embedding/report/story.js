const sheets=all('.sheet'), records=all('#studies article'), tracks=sheets.map(()=>{const k=document.createElement('i'); $('track').append(k);return k});
const reader=()=>document.body.classList.contains('reading');
const findIndex=()=>Math.max(0,sheets.findIndex(p=>p.id===location.hash.slice(1)));
let page=findIndex(), locked=false;
const pad=n=>String(n).padStart(2,'0');
function paint(){
 sheets.forEach((s,i)=>{s.classList.toggle('current',i===page);tracks[i].className=i===page?'here':i<page?'on':'';});
 all('[data-jump]').forEach((e,i)=>e.classList.toggle('selected',i===page));
 $('num').textContent=pad(page+1)+'  /  '+pad(sheets.length);
 $('prev').disabled=page===0;$('next').disabled=page===sheets.length-1;
}
function setPage(index){
 page=Math.min(sheets.length-1,Math.max(0,index));paint();
 history.replaceState(null,'','#'+sheets[page].id);
 if(reader()){sheets[page].scrollIntoView({block:'start'})}else scrollTo(0,0);
}
function toggleReading(){
 const willRead=!reader();
 document.body.classList.toggle('reading',willRead);document.body.classList.toggle('deck',!willRead);
 $('reading').querySelector('span').textContent=willRead?'逐页展示':'连续阅读';
 $('reading').setAttribute('aria-pressed',String(willRead));setPage(page);
}
$('reading').onclick=toggleReading;
$('menu').onclick=()=>{$('contents').showModal();$('contents').querySelector('.selected').scrollIntoView({block:'nearest'})};
all('[data-jump]').forEach(b=>b.onclick=()=>{$('contents').close();setPage(+b.dataset.jump)});
$('prev').onclick=()=>setPage(page-1);$('next').onclick=()=>setPage(page+1);
$('printSlides').onclick=()=>window.print();
function refSelect(id){
 $('pick').value=id;records.forEach(r=>r.hidden=r.id!==id);
 all('#localRefs button').forEach(b=>b.classList.toggle('selected',b.dataset.ref===id));
 $('appendix').scrollTop=0;syncDetails();
}
function openRecord(id){
 const selected=all('#stage .current [data-ref]').map(b=>b.cloneNode(true));
 $('localRefs').replaceChildren(...selected);
 selected.forEach(b=>b.onclick=()=>refSelect(b.dataset.ref));
 $('appendix').showModal();refSelect(id||selected[0].dataset.ref);
}
function syncDetails(){
 const ds=all('#studies article:not([hidden]) details');
 $('expand').hidden=ds.length===0;$('expand').style.display=ds.length?'':'none';
 $('expand').textContent=ds.every(d=>d.open)?'收起附表':'展开附表';
}
all('#studies details').forEach(el=>el.addEventListener('toggle',syncDetails));
$('pick').onchange=e=>refSelect(e.target.value);
$('allReports').onclick=()=>{openRecord('sources')};
$('reference').onclick=()=>openRecord();
all('#stage [data-ref]').forEach(b=>b.onclick=()=>openRecord(b.dataset.ref));
$('expand').onclick=()=>{
 const ds=all('#studies article:not([hidden]) details');
 const expand=ds.some(d=>!d.open);
 ds.forEach(d=>d.open=expand);$('expand').textContent=expand?'收起附表':'展开附表';
};
for(const dlg of [$('contents'),$('appendix')]){
 dlg.querySelector('[data-close]').onclick=()=>dlg.close();
 dlg.addEventListener('click',e=>{const r=dlg.getBoundingClientRect();if(e.target===dlg&&(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom))dlg.close()});
}
all('#studies a[href^="#"]').forEach(a=>a.onclick=e=>{e.preventDefault();refSelect(a.hash.slice(1))});
async function fullscreen(){
 if(document.fullscreenElement){await document.exitFullscreen();return}
 if(reader())toggleReading();
 if(document.documentElement.requestFullscreen)await document.documentElement.requestFullscreen().catch(()=>{});
}
$('full').onclick=fullscreen;
if(!document.documentElement.requestFullscreen)$('full').style.display='none';
document.addEventListener('keydown',e=>{
 if(document.querySelector('dialog[open]')||e.altKey||e.metaKey||e.ctrlKey||e.target.matches('select,input,textarea'))return;
 const k=e.key;
 if(k==='f'||k==='F'){fullscreen();return}
 if(k==='Home'||k==='End'){e.preventDefault();setPage(k==='Home'?0:sheets.length-1);return}
 if(k==='ArrowRight'||k==='PageDown'||k==='ArrowLeft'||k==='PageUp'||(k===' '&&!reader()&&!e.target.matches('button'))){
 e.preventDefault();setPage(page+(['ArrowLeft','PageUp'].includes(k)?-1:1))
 }
});
$('stage').addEventListener('click',e=>{
 if(e.target.closest('button,a'))return;
 if(e.target.closest('figure.plot svg')){
 const plot=e.target.closest('figure.plot');
 const copy=plot.querySelector('svg').cloneNode(true);copy.setAttribute('width','1160');copy.setAttribute('font-family','Microsoft YaHei, sans-serif');
 picture.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(new XMLSerializer().serializeToString(copy));
 picture.alt=plot.querySelector('.chartTitle').textContent;$('imageLabel').textContent=picture.alt;
 picture.classList.toggle('large',innerWidth<700);$('size').textContent=innerWidth<700?'适应窗口':'原图尺寸';modal.showModal();picture.parentNode.scrollTo(0,0);
 }else if(document.fullscreenElement){setPage(page+(e.clientX<innerWidth*.18?-1:1))}
});
let start=null;
$('stage').addEventListener('touchstart',e=>{start=null;if(e.touches.length===1&&!e.target.closest('button,.compact'))start=[e.touches[0].clientX,e.touches[0].clientY]},{passive:true});
$('stage').addEventListener('touchend',e=>{if(!start||reader()||e.touches.length)return;
 const x=e.changedTouches[0].clientX-start[0],y=e.changedTouches[0].clientY-start[1];
 if(Math.abs(x)>65&&Math.abs(y)<Math.abs(x)*.5)setPage(page+(x<0?1:-1));start=null},{passive:true});
addEventListener('scroll',()=>{
 if(!reader()||locked)return;locked=true;requestAnimationFrame(()=>{
 locked=false;let i=0;sheets.forEach((s,j)=>{if(s.getBoundingClientRect().top<innerHeight*.38)i=j});
 if(i!==page){page=i;paint();history.replaceState(null,'','#'+sheets[page].id)}
 })
},{passive:true});
addEventListener('hashchange',()=>{const id=location.hash.slice(1);
 if(records.some(r=>r.id===id))openRecord(id);else setPage(findIndex())});
paint();
if(records.some(r=>r.id===location.hash.slice(1)))openRecord(location.hash.slice(1));
