"""Render both complete browsing views from data/papers.json (standard library only)."""
from pathlib import Path
import json,collections,re,html
R=Path(__file__).resolve().parents[1]
P=json.loads((R/'data/papers.json').read_text());T=json.loads((R/'data/taxonomy.json').read_text())
P.sort(key=lambda p:(p['year'],p['date'],p.get('first_preprint_date',''),p['title']),reverse=True)
Y=sorted({p['year'] for p in P},reverse=True);counts=collections.Counter(p['year'] for p in P)
def anchor(c):return 'category-'+c.lower().replace('.','-')
def mdtitle(t):return t.replace('[','\\[').replace(']','\\]')
def status(p):
 if p['status']=='preprint':return 'arXiv preprint'
 return p['venue']+(' · accepted, author-reported' if p['status']=='accepted-author-reported' else '')
def link(p):return 'https://doi.org/'+p['doi'] if p.get('doi') and p['status']=='published' else p['url']
def source(p):
 if p['status']=='preprint':return 'arXiv'
 v=p['venue']
 return {'Arxiv':'arXiv','recsys':'RecSys','Findings of ACL':'ACL Findings','Findings of EMNLP':'EMNLP Findings','MFMB @ ICAIF workshop (non-archival)':'ICAIF Workshop (MFMB, non-archival)'}.get(v,v.replace(' workshop',' Workshop'))
def entry(p,view):
 s=f'- <a id="{view}-{p["id"]}"></a>({source(p)} {p["year"]}) **[{mdtitle(p["title"])}]({link(p)})**.'
 if p['status']=='accepted-author-reported':s+=' *Accepted, author-reported*.'
 if p.get('arxiv') and link(p)!='https://arxiv.org/abs/'+p['arxiv']:s+=f' [arXiv](https://arxiv.org/abs/{p["arxiv"]}).'
 for i,u in enumerate(p.get('code',[])):s+=f' [Code{str(i+1) if i else ""}]({u}).'
 if view=='year':s+=f' [{T[p["category"]][-1]}](#{anchor(p["category"])}).'
 else:s+=f' [Year view](#year-{p["id"]}).'
 if p['relevance']=='related':s+=' **Related context**.'
 if p['category'].startswith('P.'):s+=' **Personalization extension**.'
 if p['verification']!='inherited':s+='\n  '+p['rationale']
 return s
header='''# Awesome Cold-Start Recommendation and Personalization

<div align="center">
<img src="figs/KnowledgeScope_CSR.png" alt="Knowledge scopes for cold-start recommendation" width="650"/>
</div>

<div align="center">
  <a href="https://awesome.re"><img src="https://awesome.re/badge.svg" alt="Awesome"/></a>
  <a href="https://github.com/YuanchenBei/Awesome-Cold-Start-Recommendation/pulls"><img src="https://img.shields.io/badge/PRs-welcome-brightgreen.svg" alt="PRs welcome"/></a>
  <a href="https://github.com/YuanchenBei/Awesome-Cold-Start-Recommendation/stargazers"><img src="https://img.shields.io/github/stars/YuanchenBei/Awesome-Cold-Start-Recommendation?style=social" alt="GitHub stars"/></a>
</div>

📚 A curated collection of research on **cold-start recommendation** and **cold or sparse-user personalization**. The core taxonomy follows our survey's four knowledge sources: content features, graph relations, domain information, and world knowledge from LLMs.

**Survey:** [arXiv:2501.01945](https://arxiv.org/abs/2501.01945). The current revised manuscript is titled *Cold-Start Recommendation and Personalization in the Era of LLMs: A Comprehensive Survey and Roadmap*. The citation below retains the title of the public arXiv record until that record is updated.

🎓 **News:** [IEEE BigData 2026 tutorial: Cold-Start Recommendation: A Knowledge-Centric Perspective](https://yuanchenbei.github.io/tutorial/bigdata2026/) (December 14, 2026, 14:00–16:00 MST, Phoenix).

*Continuously updating!*

🤗 Contributions and corrections are welcome. Please provide a primary paper link and explain the cold-start setting or the relevance to personalization.

'''
head=header+f'**Catalog snapshot: December 6, 2026. {len(P)} unique research works.** Both views below list the same works once each. Surveys and tool links are separate and are not counted as additional research works.\n\n'
head+='## Contents\n\n- **Browse by year:** '+ ' · '.join(f'[{y}](#year-{y})' for y in Y)+'\n- [Browse the full taxonomy](#taxonomy-tree)\n- [Papers by category](#papers-by-category)\n- [Surveys](#survey-papers) · [Tools](#open-source-toolkit) · [Citation](#citation)\n\n'
head+='<a id="taxonomy-tree"></a>\n## Taxonomy tree\n\n'
head+='The first four branches follow the manuscript. Broader personalization and evaluation resources are browsing extensions, not additional knowledge scopes. The semantic-ID branch also includes related generative architectures; an LLM is not implied by tokenization or a Transformer alone.\n\n'
lastscope=lastgroup=None
for c,path in T.items():
 scope,group,label=path
 if scope!=lastscope:
  head+=f'- **{scope}**\n';lastscope=scope;lastgroup=None
 if group!=lastgroup:head+=f'  - {group}\n';lastgroup=group
 head+=f'    - [🚩 {label}](#{anchor(c)})\n'
head+='\n## Papers by year\n\nNewest cited version first. When only a year is known, the entry follows precisely dated entries from that year; no month or day is invented.\n\n'
lines=[head]
for y in Y:
 lines.append(f'<a id="year-{y}"></a>\n### {y}\n\n[Contents](#contents) · [Taxonomy](#taxonomy-tree)\n')
 lines.extend(entry(p,'year')+'\n' for p in P if p['year']==y)
lines.append('<a id="papers-by-category"></a>\n## Papers by category\n\nEach work has one primary category. Cross-cutting mechanisms are described in the entry and its [registry record](data/papers.json).\n')
lastscope=lastgroup=None
for c,path in T.items():
 scope,group,label=path
 if scope!=lastscope:lines.append(f'### {scope}\n');lastscope=scope;lastgroup=None
 if group!=lastgroup:lines.append(f'#### {group}\n');lastgroup=group
 lines.append(f'<a id="{anchor(c)}"></a>\n##### 🚩 {label}\n\n[Contents](#contents) · [Taxonomy](#taxonomy-tree)\n')
 pp=[p for p in P if p['category']==c]
 lines.extend(entry(p,'category')+'\n' for p in pp)
 if not pp:lines.append('No entries in this snapshot.\n')
lines.append((R/'docs/resources_footer.md').read_text())
(R/'README.md').write_text('\n'.join(lines))
# Standalone offline review view. No external scripts, fonts, or services.
E=html.escape
cards=[]
for p in P:
 a=f'<a href="{E(link(p))}" target="_blank" rel="noopener">{E(p["title"])}</a>'
 notes='' if p['verification']=='inherited' else '<p>'+E(p['rationale'])+'</p>'
 category=' / '.join(T[p['category']]);tags=E(status(p))+' · '+str(p['year'])+' · '+E(p['relevance'])
 code=' '.join(f'<a href="{E(u)}" target="_blank" rel="noopener">Code</a>' for u in p['code'])
 search=E((p['title']+' '+category+' '+p['rationale']+' '+p['venue']).lower())
 cards.append(f'<article data-year="{p["year"]}" data-category="{p["category"]}" data-search="{search}" data-status="{p["status"]}" data-rel="{p["relevance"]}"><small>{tags}</small><h3>{a}</h3><div class="path">{E(category)}</div>{notes}{code}</article>')
options=''.join(f'<option value="{y}">{y}</option>' for y in Y)
catoptions=''.join(f'<option value="{c}">{E(" / ".join(path))}</option>' for c,path in T.items())
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Cold-Start Literature · Local Review</title><style>
:root{color-scheme:light;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#16324b;background:#f4f7fa}body{margin:0}header,main{max-width:1100px;margin:auto;padding:28px}header{padding-bottom:16px}h1{font-size:32px;margin:10px 0}h2{font-size:22px;margin-top:35px}.eyebrow{color:#426c86;font-size:13px;letter-spacing:2px}p{line-height:1.65}nav{position:sticky;top:0;background:#f4f7faf5;border-bottom:1px solid #d2dde4;padding:12px;z-index:2}.controls{max-width:1100px;margin:auto;display:flex;flex-wrap:wrap;gap:8px}input,select,button{font:inherit;border:1px solid #b7c8d5;border-radius:7px;background:white;padding:10px;max-width:100%}input{flex:1;min-width:220px}button{cursor:pointer}button.active{background:#204d68;color:white}.count{font-size:14px;color:#526d7d;margin:0}article{background:white;border:1px solid #dee7ec;border-radius:10px;padding:20px;margin:12px 0}article h3{font-size:18px;line-height:1.45;margin:8px 0}a{color:#0b587e;text-decoration:none}a:hover{text-decoration:underline}.path{font-size:12px;color:#5e7787}small{color:#567286}article p{font-size:14px;margin:10px 0}.notice{background:#e8f0f5;padding:16px;border-radius:8px;font-size:14px}footer{padding:25px;color:#607785;font-size:13px}@media(max-width:600px){header,main{padding:18px}h1{font-size:26px}article{padding:15px}select{width:100%}}
</style><header><div class="eyebrow">LOCAL REVIEW · 2026-12-06</div><h1>Cold-Start Recommendation<br>and Personalization</h1><p>按年份倒序浏览，或切换到完整分类目录。所有条目来自同一份去重清单。</p><div class="notice">''' + f'{len(P)} 篇独立研究条目 · 2026：{counts[2026]} 篇 · 2025：{counts[2025]} 篇。<br>这是扩展后的仓库清单，与论文截至 2026 年 8 月的固定 342 篇统计不同。所有内容仅保存在本地。' + '''</div><p><a href="README.md">README</a> · <a href="docs/METHODOLOGY.md">核对说明</a> · <a href="data/papers.json">完整数据</a></p></header><nav><div class="controls"><button id="years" class="active">年份视图</button><button id="cats">分类视图</button><input id="q" aria-label="搜索文献" placeholder="搜索标题、方法或关键词"><select id="year"><option value="">全部年份</option>'''+options+'''</select><select id="cat"><option value="">全部分类</option>'''+catoptions+'''</select><select id="status"><option value="">全部发表状态</option><option value="published">已发表</option><option value="accepted-author-reported">作者声明接收</option><option value="preprint">预印本</option></select><select id="rel"><option value="">全部相关性</option><option value="direct">直接相关</option><option value="related">关联背景</option><option value="historical">原仓库保留条目</option></select></div></nav><main><p id="count" class="count"></p><div id="list"></div><template id="papers">'''+''.join(cards)+'''</template></main><footer>本地审阅版本。分类依据和来源记录见 data/papers.json；未提交到 GitHub。</footer><script>
const categories='''+json.dumps(T)+''';const records=[...document.querySelector('#papers').content.children];let mode='year';function render(){const q=document.querySelector('#q').value.trim().toLowerCase();const y=document.querySelector('#year').value,c=document.querySelector('#cat').value,s=document.querySelector('#status').value,r=document.querySelector('#rel').value;const chosen=records.filter(x=>(!q||x.dataset.search.includes(q))&&(!y||x.dataset.year===y)&&(!c||x.dataset.category===c)&&(!s||x.dataset.status===s)&&(!r||x.dataset.rel===r));const root=document.querySelector('#list');root.replaceChildren();document.querySelector('#count').textContent=`显示 ${chosen.length} 篇独立条目`;const groups=mode==='year'?[...new Set(chosen.map(x=>x.dataset.year))]:Object.keys(categories).filter(k=>chosen.some(x=>x.dataset.category===k));for(const key of groups){const h=document.createElement('h2');h.textContent=mode==='year'?key:categories[key].join(' / ');root.append(h);for(const x of chosen.filter(x=>(mode==='year'?x.dataset.year:x.dataset.category)===key))root.append(x.cloneNode(true));}document.querySelector('#years').classList.toggle('active',mode==='year');document.querySelector('#cats').classList.toggle('active',mode==='category');}document.querySelector('#years').onclick=()=>{mode='year';render()};document.querySelector('#cats').onclick=()=>{mode='category';render()};for(const id of ['q','year','cat','status','rel'])document.querySelector('#'+id).addEventListener('input',render);render();</script></html>'''
(R/'LOCAL_PREVIEW.html').write_text(page)
print('Rendered README and offline preview:',len(P),'works')
