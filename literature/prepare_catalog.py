"""Prepare the reviewed bibliography and Zotero import without touching Zotero."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
read_first = {
    'xu2026curewm', 'tan2026fierce', 'qiu2026adwm', 'wang2026ppguide',
    'park2026hideandseek', 'luo2026critichack', 'xu2025faildetect',
}
year_override = {'nakamoto2025vgps': 2025, 'duan2025aha': 2025}
records = []
for filename, group in [
    ('monitoring_context.json', 'monitoring'),
    ('failure_monitoring.json', 'monitoring'),
    ('action_critics.json', 'critics'),
    ('decision_evaluation.json', 'evaluation'),
]:
    data = json.loads((ROOT / filename).read_text())
    for p in data['papers'] + data.get('background_screened', []):
        key = p.get('id', p.get('key'))
        urls = p.get('source_urls', [])
        arxiv = p.get('arxiv')
        url = p.get('url') or urls[0]
        pdf = p.get('pdf_url') or next((u for u in urls if '/pdf/' in u or u.endswith('.pdf')), None)
        if not pdf and arxiv:
            pdf = 'https://arxiv.org/pdf/' + arxiv
        if group == 'critics':
            selected = p['zotero_priority'] <= 2
        else:
            selected = p.get('recommend_zotero', p.get('recommended_zotero_import', False))
        year = p.get('year') or year_override.get(key) or int(p['date'][:4])
        category = 'infrastructure' if p.get('category') == 'infrastructure' else group
        annotation = p.get('annotation') or p.get('overlap') or p.get('project_implication')
        assert annotation, key
        depth = p.get('reading_depth', p.get('read_depth'))
        evidence = p.get('evidence', p.get('anchors', []))
        tags = ['DML', 'DML/' + category, 'DML/read-first' if key in read_first else 'DML/context']
        if 'preprint' in p['venue'].lower() or 'arxiv' in p['venue'].lower():
            tags.append('DML/preprint')
        venue = p['venue']
        if key == 'park2026hideandseek':
            venue = 'arXiv preprint; author comments state NeurIPS 2026, proceedings not independently verified'
        records.append({
            'citation_key': key, 'title': p['title'], 'authors': p['authors'],
            'year': year, 'venue': venue, 'arxiv': arxiv, 'doi': p.get('doi'),
            'url': url, 'pdf_url': pdf, 'category': category,
            'selected_for_zotero': selected, 'read_first': key in read_first,
            'reading_depth': depth, 'annotation': annotation, 'evidence': evidence,
            'tags': tags, 'source_record': filename,
            'metadata_note': p.get('metadata_note', ''),
            'cautions': p.get('cautions', []),
            'code_url': p.get('code_url') or p.get('code', {}).get('url'),
        })

assert len(records) == len({r['title'].lower() for r in records})
assert len([r for r in records if r['selected_for_zotero']]) == 29
catalog = {'review_date': '2026-10-16', 'papers_screened': len(records),
           'zotero_selected': 29, 'collection_name': 'DML — Action Sensitivity Literature',
           'collection_key': '3BKG7GF2', 'records': records}
(ROOT / 'literature_catalog.json').write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + '\n')

def esc(s):
    return str(s).replace('\\', '').replace('{', '(').replace('}', ')').replace('&', '\\&').replace('%', '\\%').replace('_', '\\_')

def bib(r):
    preprint = 'preprint' in r['venue'].lower() or 'arxiv' in r['venue'].lower()
    kind = 'article' if preprint else 'inproceedings'
    venue = ('arXiv preprint arXiv:' + r['arxiv']) if preprint and r['arxiv'] else r['venue']
    # A proceedings record may link the preprint, but an arXiv DOI is not a proceedings DOI.
    doi = r['doi']
    if doi and doi.lower().startswith('10.48550/arxiv') and not preprint:
        doi = None
    annotation = ('Review date: 2026-10-16. ' + r['annotation'] + '\n\nReading depth: ' + r['reading_depth'] +
                  '\n\nEvidence anchors: ' + '; '.join(r['evidence']) +
                  '\n\nPublication status: ' + r['venue'])
    if r['metadata_note']:
        annotation += '\n\nMetadata: ' + r['metadata_note']
    if r['cautions']:
        annotation += '\n\nCautions: ' + '; '.join(r['cautions'])
    fields = {'title': '{' + esc(r['title']) + '}',
              'author': ' and '.join(esc(a) for a in r['authors']),
              'year': str(r['year']), 'journal' if preprint else 'booktitle': esc(venue),
              'url': r['url'], 'keywords': ', '.join(r['tags']), 'annote': esc(annotation)}
    if r['arxiv']:
        fields['eprint'] = r['arxiv']
        fields['archivePrefix'] = 'arXiv'
    if doi:
        fields['doi'] = doi
    if r['pdf_url']:
        fields['pdf'] = r['pdf_url']
    return '@' + kind + '{' + r['citation_key'] + ',\n' + ',\n'.join('  ' + k + ' = {' + v + '}' for k,v in fields.items()) + '\n}\n'

selected = [r for r in records if r['selected_for_zotero']]
(ROOT / 'curated_references.bib').write_text('\n'.join(map(bib, selected)))
(ROOT / 'zotero_remaining_import.bib').write_text('\n'.join(bib(r) for r in selected if r['citation_key'] != 'foresight2026'))
print(json.dumps({'screened': len(records), 'selected': len(selected), 'remaining_to_import': len(selected)-1}))
