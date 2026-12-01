'use strict';
const C=window.AtlasCore;
const $=id=>document.getElementById(id);
const h=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let data,items,state=C.emptyState(),expanded=new Set(),selectedStudy=null,lastFocus=null,language='zh',toastTimer;
const b=(zh,en)=>language==='en'?en:zh;
const record=x=>language==='en'?{...x,...x.en}:x;
const meta=()=>language==='en'?{...data,...data.en}:data;
const controllers=()=>({...C.controllers,unknown:b('待确认','Unverified')});
const roles=()=>({method:b('方法研究','Method study'),benchmark:b('评测基准','Benchmark'),tool:b('评估工具','Evaluation tool'),study:b('实证研究','Empirical study')});
const evidences=()=>({primary:b('已读原文首页 / 摘要','Paper title page / abstract read'),survey:b('依据综述整理','Survey record'),publisher:b('论文原始页面','Original paper page')});
const categoryShort={cuda:'CUDA',dsl:'High-level DSL',alt:'Alternative HW',cross:'Cross-platform',unseen:'Unseen ISA'};
const categories=()=>Object.fromEntries(Object.entries(C.categories).map(([k,c])=>[k,{...c,name:b(c.name,categoryShort[k]),full:b(c.full,c.en)}]));
const views=()=>({map:b('文献地图','Literature map'),timeline:b('时间演化','Timeline'),sources:b('数据与依据','Data & evidence')});
const dateLabel=x=>C.dateLabel(x,language);
const scopes=()=>({all:b('全部文献','All studies'),survey:b('综述快照','Survey snapshot'),updates:b('网站补充','Catalog additions')});
const scopeCounts=()=>({all:items.length,survey:data.items.length,updates:items.length-data.items.length});
const yearLabels=()=>Object.fromEntries([...new Set(items.map(x=>String(x.year||'unknown')))].sort().map(year=>[year,year==='unknown'?b('待核实','Unverified'):year]));
const timelineMonths=()=>{
 const months=items.filter(x=>x.year&&x.month).map(x=>`${x.year}-${String(x.month).padStart(2,'0')}`).sort();
 if(!months.length)return [];
 const current=new Date(`${months[0]}-01T00:00:00Z`), last=months.at(-1), output=[];
 while(current.toISOString().slice(0,7)<=last){output.push(current.toISOString().slice(0,7));current.setUTCMonth(current.getUTCMonth()+1);}
 return output;
};
const monthLabel=key=>language==='en'?new Intl.DateTimeFormat('en',{month:'long',timeZone:'UTC'}).format(new Date(key+'-01T00:00:00Z')):Number(key.slice(5))+' 月';
function readLanguage(){
 const value=new URLSearchParams(location.search).get('lang');
 if(['en','zh'].includes(value))return value;
 try{const saved=window.localStorage?.getItem('kernel-atlas-language');if(['en','zh'].includes(saved))return saved;}catch{}
 return 'zh';
}
function applyLanguage(){
 document.documentElement.lang=language==='en'?'en':'zh-CN';
 document.title=b('Kernel Atlas · GPU 内核优化文献地图','Kernel Atlas · GPU Kernel Research Map');
 for(const el of document.querySelectorAll('[data-en]')){
  if(!el.hasAttribute('data-zh'))el.setAttribute('data-zh',el.textContent);
  el.textContent=el.getAttribute('data-'+language);
 }
 for(const attr of ['aria-label','placeholder','title','content'])for(const el of document.querySelectorAll('[data-en-'+attr+']')){
  if(!el.hasAttribute('data-zh-'+attr))el.setAttribute('data-zh-'+attr,el.getAttribute(attr)||'');
  el.setAttribute(attr,el.getAttribute('data-'+language+'-'+attr));
 }
 $('languageSelect').value=language;
 $('detailLanguage').textContent=b('English','中文');
 $('detailLanguage').setAttribute('aria-label',b('将研究详情切换为英文','Switch study details to Chinese'));
}
function setLanguage(value){
 if(!['zh','en'].includes(value))return;
 language=value;try{window.localStorage?.setItem('kernel-atlas-language',language);}catch{}
 applyLanguage();renderFilters();render();if(selectedStudy)detail(selectedStudy,true);
}
function loadState(){
 const p=new URLSearchParams(location.search);language=readLanguage();
 const valid=(key,list)=>p.get(key)?.split(',').filter(x=>list.includes(x))||[];
 state.scope=['survey','updates'].includes(p.get('scope'))?p.get('scope'):'all';
 state.category=Object.keys(C.categories).includes(p.get('p'))?p.get('p'):null;
 state.controllers=valid('c',Object.keys(C.controllers));state.years=(p.get('y')||'').split(',').filter(x=>/^(?:20\d{2}|unknown)$/.test(x));state.roles=valid('r',Object.keys(C.roles));state.evidence=valid('e',Object.keys(C.evidences));
 state.query=(p.get('q')||'').slice(0,300);state.sort=['earliest','name','latest'].includes(p.get('sort'))?p.get('sort'):'latest';state.view=['timeline','sources','map'].includes(p.get('view'))?p.get('view'):'map';state.month=/^20\d{2}-(0[1-9]|1[0-2])$/.test(p.get('month')||'')?p.get('month'):null;
}
function saveState(){
 const p=new URLSearchParams();p.set('lang',language);
 if(state.scope!=='all')p.set('scope',state.scope);
 if(state.category)p.set('p',state.category);
 for(const[k,v]of Object.entries({c:state.controllers,y:state.years,r:state.roles,e:state.evidence}))if(v.length)p.set(k,v.join(','));
 if(state.query)p.set('q',state.query);if(state.sort!=='latest')p.set('sort',state.sort);if(state.view!=='map')p.set('view',state.view);if(state.month)p.set('month',state.month);if(selectedStudy)p.set('study',selectedStudy.id);
 if(location.protocol!=='file:')history.replaceState(null,'','?'+p+location.hash);
}
function checkRows(field,labels){return Object.entries(labels).map(([v,label])=>{const count=items.filter(x=>field==='controllers'?x.controllers.includes(v):field==='roles'?x.roles.includes(v):x.evidence===v).length;return `<label class="check-row"><input type="checkbox" name="${field}" value="${v}" ${state[field].includes(v)?'checked':''}><span>${label}</span><span class="filter-count">${count}</span></label>`}).join('');}
function renderFilters(){
 $('controllerFilters').innerHTML=checkRows('controllers',controllers());$('roleFilters').innerHTML=checkRows('roles',roles());$('evidenceFilters').innerHTML=checkRows('evidence',evidences());
 $('yearFilters').innerHTML=Object.entries(yearLabels()).map(([v,n])=>`<label class="year-option"><input type="checkbox" name="years" value="${v}" ${state.years.includes(v)?'checked':''}><span>${n}</span></label>`).join('');
}
function categoryCards(){const base=C.filter(items,state,'category');$('categories').innerHTML=Object.entries(categories()).map(([k,c])=>{const n=base.filter(x=>x.category===k).length,total=items.filter(x=>x.category===k).length;return `<button class="category-card ${state.category===k?'selected':''}" data-category="${k}" style="--cat:${c.color}" aria-pressed="${state.category===k}"><div class="category-top"><span class="category-icon" aria-hidden="true">${c.icon}</span><span class="category-number">${String(n).padStart(2,'0')}</span></div><h3>${c.name}</h3><small>${c.en}</small><div class="category-line"><span style="width:${Math.round(total/items.length*100)}%"></span></div></button>`}).join('');$('allCategories').setAttribute('aria-pressed',String(!state.category));}
function filterChips(){let chips=[];if(state.category)chips.push(['category',state.category,categories()[state.category].name]);for(const [field,labels]of [['controllers',controllers()],['years',yearLabels()],['roles',roles()],['evidence',evidences()]])for(const v of state[field])chips.push([field,v,labels[v]]);if(state.month)chips.push(['month',state.month,state.month]);if(state.query)chips.push(['query','',b('搜索：','Search: ')+state.query]);$('activeFilters').innerHTML=chips.map(([f,v,n])=>`<button class="filter-chip" data-remove="${f}" data-value="${h(v)}" aria-label="${b('移除筛选','Remove filter')} ${h(n)}">${h(n)}<span aria-hidden="true">×</span></button>`).join('');}
function tags(x){return x.controllers.length?x.controllers.map(k=>`<span class="tag ${k}">${controllers()[k]}</span>`).join(''):`<span class="tag">${b('控制器不适用','Controller N/A')}</span>`;}
function card(x){const r=record(x);return `<button class="study-card" data-study="${x.id}" aria-label="${b('查看研究详情：','View study details: ')}${h(x.name)}"><div class="card-meta">${x.roles.map(r=>`<span class="role-mark ${r}">${({method:'METHOD',benchmark:'BENCHMARK',tool:'TOOL',study:'STUDY'})[r]}</span>`).join('')}${x.scope==='updates'?`<span class="update-badge">${b('网站补充','Catalog addition')}</span>`:''}<time>${dateLabel(x)}</time></div><h3>${h(x.name)}</h3><p class="summary">${h(r.summary)}</p><div class="card-tags">${tags(x)}${x.notes.length?`<span class="tag unknown">${b('有待确认项','Review notes')}</span>`:''}</div><div class="card-bottom"><span class="source-indicator"><span class="source-dot ${x.evidence}"></span>${evidences()[x.evidence]}${x.firstDate?b(' · v1 日期已读',' · v1 date read'):''}</span><span class="card-arrow" aria-hidden="true">↗</span></div></button>`;}
function renderMap(filtered){
 if(!filtered.length)return empty();
 return Object.entries(categories()).map(([k,c])=>{const group=filtered.filter(x=>x.category===k);if(!group.length)return '';const visible=expanded.has(k)?group:group.slice(0,6);return `<section class="group" style="--cat:${c.color}"><div class="group-head"><span class="group-dot"></span><h2>${c.full}</h2><span class="group-count">${group.length}</span><span class="group-sub">${c.en.toUpperCase()}</span></div><div class="study-grid">${visible.map(card).join('')}</div>${group.length>6?`<div class="more-row"><button class="more-button" data-expand="${k}">${expanded.has(k)?b('收起研究','Show fewer'):b('查看其余 '+(group.length-6)+' 项研究','Show '+(group.length-6)+' more studies')} <span aria-hidden="true">${expanded.has(k)?'↑':'↓'}</span></button></div>`:''}</section>`}).join('');
}
function empty(){return `<div class="empty"><strong>${b('这组条件下还没有研究','No studies match these filters')}</strong><p>${b('试着移除一项筛选，或使用更简短的关键词。','Remove a filter or try a shorter search term.')}</p><button data-reset>${b('清除全部筛选','Clear all filters')}</button></div>`;}
function timeChip(x){return `<button class="time-study" data-study="${x.id}" style="--cat:${C.categories[x.category].color}">${h(x.name)}<small>${x.firstDate?b('v1 提交','v1 submission'):b('稿件日期','Manuscript date')}</small></button>`;}
function renderTimeline(filtered){
 if(!filtered.length)return empty();
 const {buckets,unknown}=C.timeline(filtered),max=Math.max(1,...Object.values(buckets).map(x=>x.length));
 const legend=Object.values(categories()).map(c=>`<span><i style="--cat:${c.color}"></i>${c.name}</span>`).join('');
 const months=timelineMonths();
 const bars=months.map(key=>{const g=buckets[key]||[];return `<button class="chart-column" data-month="${key}" aria-label="${b('筛选','Filter')} ${key}, ${g.length} ${b('项研究','studies')}" aria-pressed="${state.month===key}"><span class="bar-count">${g.length||''}</span><div class="bar" style="height:${g.length/max*130}px">${Object.entries(C.categories).map(([k,c])=>{const n=g.filter(x=>x.category===k).length;return n?`<span class="bar-segment" style="--cat:${c.color};height:${n/g.length*100}%"></span>`:''}).join('')}</div></button>`}).join('');
 const labels=months.map(m=>`<span>${m.slice(5)==='01'?m.slice(0,4):language==='en'?monthLabel(m).slice(0,3):m.slice(5)+'月'}</span>`).join('');
 const byYear={};for(const [key,group]of Object.entries(buckets).sort())(byYear[key.slice(0,4)]??=[]).push([key,group]);
 let html=`<div class="timeline-intro"><div><h2>${b('沿时间，观察研究的展开','Follow the development of the field')}</h2><p>${b('按当前筛选统计。实心条含“稿件记录月份”和已读原文 v1 提交月份，不能直接解释为已核验的首发频次；点击柱形可筛选月份。日期不明的研究保留在下方。','Counts follow the current filters and combine manuscript months with paper v1 submission months. They are not verified first-publication frequencies. Select a bar to filter by month; undated studies remain below.')}</p></div></div><div class="timeline-legend">${legend}</div><div class="chart-wrap"><div class="chart-label">${b('月度研究数 · 已定位 '+(filtered.length-unknown.length)+' 项 / 月份待核实 '+unknown.length+' 项','Monthly studies · '+(filtered.length-unknown.length)+' dated / '+unknown.length+' with unverified month')}</div><div class="chart-scroll"><div class="chart" style="--months:${months.length}" role="group" aria-label="${b('按月研究数量，点击月份筛选','Monthly study counts; select a month to filter')}">${bars}</div><div class="chart-labels" style="--months:${months.length}" aria-hidden="true">${labels}</div></div></div>`;
 html+=Object.entries(byYear).map(([year,groups])=>`<section class="time-year"><h2 class="year-heading">${year}</h2><div class="year-content">${groups.map(([key,g])=>`<div class="month-block"><h3 class="month-head">${monthLabel(key)} <small>${b(g.length+' 项研究 · '+g.filter(x=>x.firstDate).length+' 项已读 v1 日期',g.length+' studies · '+g.filter(x=>x.firstDate).length+' v1 dates read')}</small></h3><div class="time-chips">${g.map(timeChip).join('')}</div></div>`).join('')}</div></section>`).join('');
 if(unknown.length)html+=`<section class="undated"><h3>${b('月份 / 年份待核实','Month / year unverified')} <span>(${unknown.length})</span></h3><p>${b('不从 arXiv 编号、修订日或参考文献年份推算首次公开月份；它们仍参与平台与控制器筛选。','First-public months are not inferred from arXiv identifiers, revision dates, or reference years. These records remain available in target and controller filters.')}</p><div class="time-chips">${unknown.map(timeChip).join('')}</div></section>`;
 return html;
}
function renderSources(){
 const counts=scopeCounts(),m=meta();
 const post=items.filter(x=>x.scope==='updates'&&x.postCutoff).length;
 return `<section class="sources-view"><div class="sources-head"><h2>${b('目录来源与收录规则','Sources and catalog scope')}</h2></div><div class="source-panels">
 <article class="source-panel"><h3>${b('综述快照','Survey snapshot')}</h3><p>${b('沿用原网站的','The original website recorded')} <strong>${counts.survey} ${b('项研究','studies')}</strong>${b('，检索截止于 2026 年 10 月 10 日。',' through the survey search cutoff of October 10, 2026.')}</p><p><a class="pending-link" href="https://github.com/luckily268/Awesome-GPU-Kernel-Optimization#overview">${b('查看综述与复现资料','See the survey and replication package')} ↗</a></p></article>
 <article class="source-panel"><h3>${b('网站补充','Catalog additions')}</h3><p><strong>${counts.updates} ${b('项补充','additions')}</strong>${b('来自持续跟踪和回补，其中',' were selected from ongoing monitoring and earlier work, including')} ${post} ${b('项的 arXiv 首次提交晚于综述截止日。筛选结果可导出，条目附论文原始链接。',' with first arXiv submissions after the survey cutoff. Records include original paper links and can be exported.')}</p><p>${b('网站补充采用定向补录。','The catalog additions are a curated update.')}</p></article>
 <article class="source-panel"><h3>${b('证据与时间','Evidence and dates')}</h3><p>${h(m.datePolicy)}</p><p>${b('补充条目使用 arXiv 原始页面标注的首次提交日期。旧条目的证据级别仍在详情中标出。','Addition dates are the first submission dates shown on arXiv. The original evidence labels remain visible in study details.')}</p></article>
 <article class="source-panel"><h3>${b('分类与去重','Classification and deduplication')}</h3><p>${h(m.dedupPolicy)}</p><p>${b('同一筛选项内取并集，不同维度取交集。单代理、多代理、训练标签可以重叠。','Options within one filter are combined with OR. Different filters are combined with AND. Controller labels can overlap.')}</p></article>
 </div></section>`;
}
function renderScope(){
 const counts=scopeCounts();
 $('scopeTabs').innerHTML=Object.entries(scopes()).map(([value,label])=>`<button type="button" class="scope-tab" data-scope="${value}" aria-pressed="${state.scope===value}">${label} <span class="scope-count">${counts[value]}</span></button>`).join('');
}
function render(){
 const filtered=C.sort(C.filter(items,state),state.sort);categoryCards();filterChips();renderScope();
 for(const el of document.querySelectorAll('[data-view]')){const on=el.dataset.view===state.view;if(el.classList.contains('nav-item'))el.classList.toggle('active',on);if(el.getAttribute('role')==='tab')el.setAttribute('aria-selected',String(on));}
 $('breadcrumbView').textContent=views()[state.view];$('resultCount').textContent=state.view==='sources'?b(items.length+' 项全库资料',items.length+' studies in corpus'):b(filtered.length+' / '+scopeCounts()[state.scope]+' 项研究',filtered.length+' / '+scopeCounts()[state.scope]+' studies');
 $('evidenceIntro').textContent=b('综述检索截至 2026-10-10。网站另补录近期成果与早期相关研究，每项均可追溯到来源。','The survey search closed on October 10, 2026. Catalog additions cover recent and earlier related work, with a source for each record.');
 $('scopeTabs').hidden=state.view==='sources';$('queryControls').hidden=state.view==='sources';$('activeFilters').hidden=state.view==='sources';$('content').innerHTML=state.view==='map'?renderMap(filtered):state.view==='timeline'?renderTimeline(filtered):renderSources();saveState();
}
function setView(v){state.view=v;render();}
function reset(){const view=state.view;state=C.emptyState();state.view=view;expanded.clear();$('searchInput').value='';$('sortSelect').value='latest';renderFilters();render();}
function detail(x,refresh=false){
 if(!refresh)lastFocus=document.activeElement;selectedStudy=x;const cat=categories()[x.category],r=record(x);
 const publication=x.scope==='updates'?`<div class="evidence-source"><strong>${b('网站补充 · 论文原始页面','Catalog addition · original paper page')}</strong><span>${h(x.title||x.name)}</span></div>`:`<div class="evidence-source"><strong>${b('综述修订稿 · 第 '+x.pages.join('、')+' 页','Revised survey · PDF page(s) '+x.pages.join(', '))}${x.ref?b(' · 参考文献 [',' · Reference [')+x.ref+']':''}</strong><span>${h(data.sourceName)}</span></div>`;
 const resourceLinks=(x.resources||[]).map(resource=>`<a class="secondary-button" href="${h(resource.url)}" target="_blank" rel="noopener noreferrer">${h(resource.label)} ↗</a>`).join('');
 $('detailContent').innerHTML=`<div class="detail-meta">${x.roles.map(k=>`<span class="tag">${roles()[k]}</span>`).join('')}<span class="review-badge">${x.evidence==='primary'?b('已读原文第1–2页','Paper pages 1–2 read'):evidences()[x.evidence]}</span><time>${dateLabel(x)}</time></div><h2 id="detailTitle">${h(x.name)}</h2><p class="detail-summary">${h(r.summary)}</p><div class="detail-taxonomy"><span>${b('研究版图','Research map')}</span><span>→</span><span class="tag" style="color:${cat.color}">${cat.full}</span><span>→</span>${tags(x)}</div><div class="detail-grid"><div class="detail-field"><span>${b('目标产物 / 编程表面','Artifact / programming surface')}</span><strong>${h(r.artifact)}</strong></div><div class="detail-field"><span>${b('时间记录','Recorded date')}</span><strong>${h(x.firstDate||x.date||dateLabel(x))}</strong></div><div class="detail-field"><span>${b('评估基准 / 工作负载','Benchmarks / workloads')}</span><strong>${h(r.benchmarks.join(' · ')||b('见原始来源','See original source'))}</strong></div><div class="detail-field"><span>${b('日期依据','Date basis')}</span><strong>${h(r.dateBasis)}</strong></div></div><section class="detail-section"><h3><span>01</span> ${b('为什么这样分类','Classification rationale')}</h3><p>${h(r.rationale)}</p></section>${x.notes.length||!x.month||x.controllers.includes('unknown')?`<div class="detail-warning"><strong>${b('待确认 / 数据边界','Unverified items / data limits')}</strong>${r.notes.map(n=>`<p>${h(n)}</p>`).join('')}${!x.month?`<p>${b('首次公开月份尚未核实；不据编号或修订日期补填。','The first-public month is unverified; identifiers and revision dates are not used to fill it.')}</p>`:''}${x.controllers.includes('unknown')?`<p>${b('现有资料不足以确定控制器标签，保留“待确认”。','Available evidence does not determine the controller label, which remains Unverified.')}</p>`:''}</div>`:''}<section class="detail-section"><h3><span>02</span> ${b('可追溯的资料','Traceable sources')}</h3>${publication}${x.original?`<div class="evidence-source"><strong>${b('提供的原始论文 · 第 '+x.original.pages+' 页','Supplied paper · pages '+x.original.pages)}</strong><span>${h(x.original.name)}</span><br><small>${b('已读首页、摘要与部分引言；不宣称已复现或验证实验结论。','The title page, abstract, and part of the introduction were read. Experimental replication or validation is not claimed.')}</small></div>`:''}${x.citation?`<p class="citation">${h(x.citation)}</p>`:`<p>${b('此条目的完整书目信息尚未核实。','Complete bibliographic information for this record is unverified.')}</p>`}</section><div class="detail-actions">${x.url?`<a class="primary-button" href="${h(x.url)}" target="_blank" rel="noopener noreferrer">${b('查看原始来源','Open original source')} <span aria-hidden="true">↗</span></a>`:`<span class="unavailable-link">${b('原始链接尚未核实','Original link unverified')}</span>`}${resourceLinks}<button class="secondary-button" data-copy="citation">${b('复制文献信息','Copy reference')}</button></div>`;
 if(!$('studyDialog').open)$('studyDialog').showModal();saveState();
}
function closeDetail(){if($('studyDialog').open)$('studyDialog').close();}
function toast(msg){$('toast').textContent=msg;$('toast').classList.add('visible');clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').classList.remove('visible'),2800);}
function exportResults(){
 const filtered=C.filter(items,state),m=meta();const payload={exportedAt:new Date().toISOString(),language,source:data.sourceName,scope:m.scope,datePolicy:m.datePolicy,filters:state,count:filtered.length,items:filtered.map(x=>{const {en,...localized}=record(x);return localized;})};
 const blob=new Blob([JSON.stringify(payload,null,2)],{type:'application/json;charset=utf-8'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='kernel-atlas-studies-'+language+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);toast(b('已导出 '+filtered.length+' 项研究及证据说明','Exported '+filtered.length+' studies with evidence notes'));
}
function bind(){
 document.addEventListener('click',e=>{
  const button=e.target.closest('button');if(!button)return;
  if(button.dataset.view){setView(button.dataset.view);return;}
  if(button.dataset.scope){const scope=button.dataset.scope;state.scope=scope;state.month=null;expanded.clear();render();$('scopeTabs').querySelector(`[data-scope="${scope}"]`).focus();return;}
  if(button.dataset.category){state.category=state.category===button.dataset.category?null:button.dataset.category;expanded.clear();render();return;}
  if(button.dataset.study){const x=items.find(i=>i.id===button.dataset.study);if(x)detail(x);return;}
  if(button.dataset.expand){if(expanded.has(button.dataset.expand))expanded.delete(button.dataset.expand);else expanded.add(button.dataset.expand);render();return;}
  if(button.dataset.month){state.month=state.month===button.dataset.month?null:button.dataset.month;render();return;}
  if(button.dataset.remove){const f=button.dataset.remove;if(Array.isArray(state[f]))state[f]=state[f].filter(x=>x!==button.dataset.value);else state[f]=f==='query'?'':null;$('searchInput').value=state.query;renderFilters();render();return;}
  if(button.hasAttribute('data-reset'))reset();
  if(button.dataset.copy&&selectedStudy){const text=selectedStudy.citation||selectedStudy.name;if(navigator.clipboard){navigator.clipboard.writeText(text).then(()=>toast(b('已复制文献信息','Reference copied'))).catch(()=>toast(b('复制失败，请从详情中选择文字复制','Copy failed. Select and copy the reference text.')));}else toast(b('当前浏览器未提供剪贴板，请选择文字复制','Clipboard unavailable. Select and copy the reference text.'));}
 });
 $('languageSelect').addEventListener('change',e=>setLanguage(e.target.value));$('detailLanguage').addEventListener('click',()=>setLanguage(language==='en'?'zh':'en'));
 $('filterForm').addEventListener('change',e=>{const {name,value,checked}=e.target;if(!Array.isArray(state[name]))return;state[name]=checked?[...new Set([...state[name],value])]:state[name].filter(x=>x!==value);expanded.clear();render();});$('filterForm').addEventListener('submit',e=>e.preventDefault());
 $('mobileFiltersToggle').addEventListener('click',event=>{const toggle=event.currentTarget;toggle.setAttribute('aria-expanded',String(toggle.getAttribute('aria-expanded')!=='true'));});
 $('resetFilters').addEventListener('click',reset);$('allCategories').addEventListener('click',()=>{state.category=null;expanded.clear();render();});
 $('searchInput').addEventListener('input',e=>{state.query=e.target.value;expanded.clear();render();});$('sortSelect').addEventListener('change',e=>{state.sort=e.target.value;render();});$('exportButton').addEventListener('click',exportResults);$('closeDialog').addEventListener('click',closeDetail);
 $('studyDialog').addEventListener('click',e=>{if(e.target===$('studyDialog')){const bounds=e.target.getBoundingClientRect();if(e.clientX<bounds.left||e.clientX>bounds.right||e.clientY<bounds.top||e.clientY>bounds.bottom)closeDetail();}});
 $('studyDialog').addEventListener('close',()=>{selectedStudy=null;saveState();if(lastFocus?.isConnected)lastFocus.focus();});
 document.addEventListener('keydown',e=>{if(e.target.getAttribute?.('role')==='tab'&&['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){const order=['map','timeline','sources'];let i=order.indexOf(state.view);i=e.key==='Home'?0:e.key==='End'?2:(i+(e.key==='ArrowRight'?1:2))%3;e.preventDefault();setView(order[i]);$(order[i]+'Tab').focus();return;}if(e.key==='/'&&!['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName)&&!$('studyDialog').open){e.preventDefault();if(state.view==='sources')setView('map');$('searchInput').focus();}});
 window.addEventListener('popstate',()=>{loadState();applyLanguage();$('searchInput').value=state.query;$('sortSelect').value=state.sort;renderFilters();render();if(selectedStudy)detail(selectedStudy,true);});
}
async function init(){try{
 loadState();applyLanguage();
 const embedded=$('catalogPayload');
 const [snapshot,update]=embedded?JSON.parse(embedded.textContent):await Promise.all(['data.json','updates.json'].map(async url=>{const response=await fetch(url);if(!response.ok)throw new Error(url+' unavailable');return response.json();}));
 data=snapshot;items=[...data.items,...update.items];
 const stamp=$('catalogDate');stamp.dateTime=update.updated;stamp.textContent=update.updated;
 $('surveyCount').textContent=data.items.length;$('updateCount').textContent=update.items.length;
 $('totalCount').textContent=items.length;$('navCount').textContent=items.length;$('searchInput').value=state.query;$('sortSelect').value=state.sort;renderFilters();bind();const linked=new URLSearchParams(location.search).get('study');render();if(linked){const x=items.find(x=>x.id===linked);if(x)detail(x);}
 window.Atlas={getState:()=>({...state}),getLanguage:()=>language,getItems:()=>items,getFiltered:()=>C.filter(items,state),openStudy:id=>{const x=items.find(x=>x.id===id);if(x)detail(x);},ready:true};
 }catch(error){$('content').innerHTML=`<div class="empty"><strong>${b('暂时无法载入研究资料','Unable to load study data')}</strong><p>${b('请刷新页面后重试。若持续出现，请检查站点文件是否完整。','Refresh and try again. If the problem continues, check that the site files are complete.')}</p></div>`;console.error(error);}}
init();
