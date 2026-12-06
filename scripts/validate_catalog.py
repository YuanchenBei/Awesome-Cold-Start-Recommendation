"""Check identity, counts, original coverage, navigation, and two-view parity."""
from pathlib import Path
import json,re,collections,unicodedata,hashlib
R=Path(__file__).resolve().parents[1];P=json.loads((R/'data/papers.json').read_text());T=json.loads((R/'data/taxonomy.json').read_text());text=(R/'README.md').read_text()
def norm(s):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',s).lower())
for key in ['id','title','doi','arxiv']:
 vals=[norm(p[key]) if key=='title' else p[key] for p in P if p.get(key)]
 assert len(vals)==len(set(vals)),f'Duplicate {key}'
ids={p['id'] for p in P}
for view in ('year','category'):
 found=re.findall(f'<a id="{view}-(p-[a-f0-9]+)">',text)
 assert len(found)==len(P) and set(found)==ids,f'{view} membership differs'
for p in P:
 assert p['category'] in T and p['taxonomy_path']==T[p['category']]
 assert p['year']==int(p['date'][:4]) and p['year']<=2026
 assert p['date']<='2026-12-06',p['date']
 assert p['status'] in ['published','accepted-author-reported','preprint']
 assert p['sources'] and p['rationale'] and p['verification']
 if p['verification']!='inherited':assert len(p['rationale'])>30
 for u in [p['url']]+p['sources']+p.get('code',[]):
  assert re.match(r'https?://[^\s]+$',u),u
 assert 'abstract' not in p,'Do not republish complete abstracts in the public registry'
anchors=set(re.findall('<a id="([^"]+)"',text));slugs=collections.Counter()
for h in re.findall(r'^#+ (.+)$',text,re.M):
 slug=re.sub(r'[^\w\- ]','',h.lower()).replace(' ','-');count=slugs[slug];slugs[slug]+=1;anchors.add(slug+('-'+str(count) if count else ''))
for dest in re.findall(r'\]\(#([^\)]+)\)',text):assert dest in anchors,f'Broken anchor {dest}'
# Local linked documents and image are present.
for file in ['docs/METHODOLOGY.md','data/papers.json','figs/KnowledgeScope_CSR.png']:assert (R/file).exists(),file
snapshot=R/'review/original_readme_records.json'
coverage='not included in portable package'
if snapshot.exists():
 originals=json.loads(snapshot.read_text());titles={norm(t) for p in P for t in [p['title']]+p.get('aliases',[])}
 for p in originals:assert norm(p['title']) in titles,('Lost original',p['title'])
 coverage=f'All {len(originals)} original title records preserved or explicitly merged.'
summary={'snapshot':'2026-12-06','unique_works':len(P),'original_unique_works_retained':sum(bool(p.get('in_original')) for p in P),'new_unique_works':sum(not p.get('in_original') for p in P),'year_counts':dict(sorted(collections.Counter(p['year'] for p in P).items(),reverse=True)),'recent':{},'category_counts':{c:sum(p['category']==c for p in P) for c in T},'checks':{'identity':'pass','two_complete_views':'pass','internal_anchors':'pass','original_coverage':coverage,'date_consistency':'pass','remote_actions':'none'}}
for y,target in [(2025,78),(2026,82)]:
 pp=[p for p in P if p['year']==y];direct=sum(p['relevance']=='direct' for p in pp)
 assert len(pp)>=target and direct>=target,(y,len(pp),direct,target)
 summary['recent'][str(y)]={'total':len(pp),'direct_cold_or_sparse_user':direct,'related_context':sum(p['relevance']=='related' for p in pp),'inherited_not_reaudited':sum(p['relevance']=='historical' for p in pp),'publication_status':dict(collections.Counter(p['status'] for p in pp)),'roles':dict(collections.Counter(p['role'] for p in pp))}
(R/'data/summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k in ['unique_works','new_unique_works','recent','checks']},indent=2))
