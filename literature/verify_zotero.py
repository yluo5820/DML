"""Verify the curated collection through Zotero's read-only local API."""
import json
import re
import urllib.request
from pathlib import Path

root=Path(__file__).resolve().parent
catalog=json.loads((root/'literature_catalog.json').read_text())
base='http://127.0.0.1:23119/api/users/0'
def get(path):
    with urllib.request.urlopen(base+path, timeout=20) as r:
        return json.load(r)
def normalize(s):
    return re.sub(r'[^a-z0-9]', '', s.lower())
items=get('/collections/3BKG7GF2/items/top?limit=100')
matches=[]
for p in catalog['records']:
    if not p['selected_for_zotero']: continue
    found=[x for x in items if normalize(x['data'].get('title','')) == normalize(p['title'])]
    if len(found)!=1:
        raise RuntimeError(f"Expected exactly one record for {p['title']}; found {len(found)}")
    item=found[0]
    children=get('/items/'+item['key']+'/children')
    notes=[x for x in children if x['data']['itemType']=='note']
    pdfs=[x for x in children if x['data']['itemType']=='attachment' and x['data'].get('url')==p['pdf_url']]
    if not notes or not pdfs:
        raise RuntimeError('Missing annotation/PDF link for '+p['title'])
    if '3BKG7GF2' not in item['data'].get('collections',[]):
        raise RuntimeError('Wrong collection for '+p['title'])
    matches.append({'citation_key':p['citation_key'],'title':p['title'],'zotero_item_key':item['key'],
                    'note_keys':[x['key'] for x in notes],'pdf_link_keys':[x['key'] for x in pdfs],
                    'pdf_link_url':p['pdf_url'],'tags':item['data'].get('tags',[])})
manifest={'verified_date':'2026-10-16','collection_name':catalog['collection_name'],
          'collection_key':'3BKG7GF2','collection_items':len(items),'matched_records':len(matches),
          'attachment_type':'linked_url; no claim of local PDF download','items':matches}
(root/'zotero_import_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in manifest.items() if k!='items'},ensure_ascii=False))
