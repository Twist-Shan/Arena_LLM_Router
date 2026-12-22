'use strict';
const $=id=>document.getElementById(id);
const all=sel=>Array.from(document.querySelectorAll(sel));
const menu=$('menu'),bar=document.querySelector('aside');
function setMenu(on){bar.classList.toggle('visible',on);menu.setAttribute('aria-expanded',String(on))}
menu.onclick=()=>setMenu(!bar.classList.contains('visible'));
all('nav a').forEach(a=>a.onclick=()=>setMenu(false));
document.addEventListener('keydown',e=>{if(e.key==='Escape')setMenu(false)});
const nav=all('nav a'),sections=nav.map(a=>$(a.hash.slice(1)));
let last=-1;
function track(){
 const i=sections.reduce((val,el,j)=>el.getBoundingClientRect().top<=124?j:val,0);
 $('progress').style.width=100*scrollY/Math.max(1,document.documentElement.scrollHeight-innerHeight)+'%';
 if(i===last)return;
 last=i;
 nav.forEach((a,j)=>a.classList.toggle('active',i===j));
 all('nav > div').forEach(d=>d.classList.toggle('shown',d===nav[i].parentNode));
 const r=nav[i].getBoundingClientRect(),q=bar.getBoundingClientRect();
 if(innerWidth>860&&(r.top<q.top||r.bottom>q.bottom))bar.scrollTop+=r.top-q.top-70
}
addEventListener('scroll',track,{passive:true});addEventListener('resize',track);track();
const details=all('details');
const sync=()=>{$('expand').textContent=details.every(d=>d.open)?'收起附表':'展开附表'};
$('expand').onclick=()=>{
 const on=details.some(d=>!d.open),t=sections[last],pos=t.getBoundingClientRect().top;
 details.forEach(d=>d.open=on);sync();scrollBy(0,t.getBoundingClientRect().top-pos);
};
details.forEach(d=>d.addEventListener('toggle',sync));
let saved;
addEventListener('beforeprint',()=>{saved=details.map(d=>d.open);details.forEach(d=>d.open=true)});
addEventListener('afterprint',()=>{if(saved)details.forEach((d,i)=>d.open=saved[i]);sync()});
$('print').onclick=async()=>{await Promise.all(all('figure img').map(img=>img.decode().catch(()=>{})));window.print()};
const modal=$('zoom'),picture=$('zoomImage');
all('figure img').forEach(img=>{
 const view=()=>{picture.src=img.src;picture.alt=img.alt;$('imageLabel').textContent=img.closest('figure').querySelector('b').textContent;
 picture.classList.remove('large');$('size').textContent='原图尺寸';modal.showModal();picture.parentNode.scrollTo(0,0)};
 img.onclick=view;img.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();view()}}
});
$('close').onclick=()=>modal.close();
$('size').onclick=picture.onclick=()=>{$('size').textContent=picture.classList.toggle('large')?'适应窗口':'原图尺寸'};
modal.onclick=e=>{if(e.target===modal)modal.close()};
function f(n){return Math.abs(n)<0.005?'0.00':n.toFixed(2).replace('-','−')}
const sign=n=>(n>=.005?'+':'')+f(n);
function output(head,rows){
 const t=document.createElement('table'),d=document.createElement('div');
 d.className='tablewrap';d.tabIndex=0;d.append(t);
 for(const [j,row] of [head,...rows].entries()){
 const tr=t.insertRow();row.forEach(x=>{const cell=document.createElement(j?'td':'th');cell.textContent=x;tr.append(cell)})}
 return d
}
for(const b of [.25,.5,1,2,3,5,7,10,12,16])$('money').add(new Option('$'+b,b));
$('money').value='5';
function compare(){
 const rows=reportData.data[$('money').value+$('est').value];
 $('compareOut').replaceChildren(output(['路由规则','增益（百分点）','95% 区间'],rows.map(([l,v,a,b])=>[l,sign(v),'['+f(a)+', '+f(b)+']'])))
}
$('money').onchange=$('est').onchange=compare;compare();
const names=reportData.names;
for(const el of [$('modelA'),$('modelB')])names.forEach((n,i)=>el.add(new Option(n,i)));
$('modelA').value='6';$('modelB').value='12';
function paired(){
 const a=+$('modelA').value,b=+$('modelB').value,d=$('pairOut');
 d.replaceChildren();
 if(a===b){d.textContent='请选择两款不同的模型。';return}
 const r=reportData.pairs[Math.min(a,b)+'-'+Math.max(a,b)];
 const m=document.createElement('div');m.className='measure';
 for(const [k,v] of [['同场投票',r.direct_votes+' 张'],['模型 A 使用占比',f(100*(a<b?r.i_share_cap:1-r.i_share_cap))+'%'],['每千次估算费用','$'+f(r.cost_cap)]]){
  const e=document.createElement('div');e.textContent=k;const n=document.createElement('b');n.textContent=v;e.append(n);m.append(e)
 }
 d.append(m,output(['指标','增益（百分点）','排名或 95% 区间'],[
 ['同占比最大预测收益',f(r.cap_pp),'第 '+r.cap_rank+' / 300'],
 ['超过更强单模的预测收益',f(r.flip_pp),'第 '+r.flip_rank+' / 300'],
 ['留出 DR 同占比收益',sign(r.dr_pp),'['+f(r.dr_pp_lo)+', '+f(r.dr_pp_hi)+']'],
 ['留出 IPS 同占比收益',sign(r.ips_pp),'['+f(r.ips_pp_lo)+', '+f(r.ips_pp_hi)+']']
 ]))
}
$('modelA').onchange=$('modelB').onchange=paired;paired();
