"""Render the evidence synthesis and annotated catalog as a readable PDF."""
import html
import json
import re
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / 'output' / 'pdf' / 'robot_failure_literature_review.pdf'
OUT.parent.mkdir(parents=True, exist_ok=True)
for name, font in [('Arial','Arial.ttf'),('Arial-Bold','Arial Bold.ttf'),('Arial-Italic','Arial Italic.ttf')]:
    pdfmetrics.registerFont(TTFont(name, '/System/Library/Fonts/Supplemental/' + font))
pdfmetrics.registerFontFamily('Arial', normal='Arial', bold='Arial-Bold', italic='Arial-Italic', boldItalic='Arial-Bold')
navy = colors.HexColor('#142C40')
teal = colors.HexColor('#117B83')
gray = colors.HexColor('#52616C')
light = colors.HexColor('#EEF4F6')
styles = {
    'title': ParagraphStyle('title', fontName='Arial-Bold', fontSize=26, leading=31, textColor=navy, spaceAfter=12),
    'subtitle': ParagraphStyle('subtitle', fontName='Arial', fontSize=12, leading=17, textColor=gray, spaceAfter=10),
    'h1': ParagraphStyle('h1', fontName='Arial-Bold', fontSize=16, leading=20, textColor=navy, spaceBefore=20, spaceAfter=10, keepWithNext=True),
    'h2': ParagraphStyle('h2', fontName='Arial-Bold', fontSize=12, leading=16, textColor=teal, spaceBefore=12, spaceAfter=8, keepWithNext=True),
    'body': ParagraphStyle('body', fontName='Arial', fontSize=10.3, leading=15.0, textColor=navy, spaceAfter=9),
    'small': ParagraphStyle('small', fontName='Arial', fontSize=8.8, leading=12.5, textColor=gray, spaceAfter=6),
    'card_title': ParagraphStyle('card_title', fontName='Arial-Bold', fontSize=11.3, leading=15, textColor=navy, spaceAfter=6),
    'cell': ParagraphStyle('cell', fontName='Arial', fontSize=9, leading=12.5, textColor=navy),
    'cellhead': ParagraphStyle('cellhead', fontName='Arial-Bold', fontSize=9, leading=12, textColor=colors.white),
    'label': ParagraphStyle('label', fontName='Arial-Bold', fontSize=9, leading=12, textColor=teal, spaceBefore=5, spaceAfter=6),
}

def clean(s):
    return str(s).replace('\u2011', '-').replace('\u2013', '-').replace('\u2014', ' - ').replace('\u2212','-')

def markup(s):
    s = clean(s)
    chunks = []
    last = 0
    for m in re.finditer(r'\[([^\]]+)\]\((https?://[^)]+)\)', s):
        chunks.append(html.escape(s[last:m.start()]))
        chunks.append('<link href="'+html.escape(m.group(2),quote=True)+'" color="#117B83">'+html.escape(m.group(1))+'</link>')
        last = m.end()
    chunks.append(html.escape(s[last:]))
    return ''.join(chunks)

def para(s, style='body'):
    return Paragraph(markup(s), styles[style])

def table(spec):
    headers = spec['headers']
    rows = [[para(x,'cellhead') for x in headers]] + [[para(x,'cell') for x in r] for r in spec['rows']]
    widths = [151,353] if len(headers)==2 else ([110,175,219] if len(headers)==3 else [504/len(headers)]*len(headers))
    t = Table(rows, colWidths=widths, repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),navy),('ROWBACKGROUNDS',(0,1),(-1,-1),[light,colors.white]),
        ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),9),('RIGHTPADDING',(0,0),(-1,-1),9),
        ('TOPPADDING',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),9),
        ('LINEBELOW',(0,0),(-1,0),0.5,teal),
    ]))
    return [t, Spacer(1,10)]

content=json.loads((ROOT/'review_content.json').read_text())
catalog=json.loads((ROOT/'literature_catalog.json').read_text())
story=[para('DML / RESEARCH REVIEW','label'),para(content['title'],'title'),
       para(content['subtitle'],'subtitle'),para(content['date']+'  |  40 papers screened  |  29 selected for Zotero','small')]
story += table({'headers':['Main recommendation','Decision to make after this review'], 'rows':[
    ['Study detector selection first','Test which validation criterion chooses a scorer that selects successful actions. Treat branch supervision and generic metric mismatch as established prior work.'],
    ['Add collection-cost analysis if feasible','Measure the tradeoff between more independent states and more alternatives at each state. Use the pilot to choose a realistic scope.'],
]})

for n,section in enumerate(content['sections'],1):
    story.append(para(str(n)+'. '+section['heading'],'h1'))
    if section.get('table'):
        story += table(section['table'])
    for p in section.get('paragraphs',[]): story.append(para(p))
    for sub in section.get('subsections',[]):
        story.append(para(sub['heading'],'h2'))
        if sub.get('table'): story += table(sub['table'])
        for p in sub.get('paragraphs',[]): story.append(para(p))
    for t in section.get('tables',[]): story += table(t)

story += [PageBreak(),para('Annotated reading list','title'),
          para('Each entry records the relevant mechanism, the contribution boundary, and how much of the source was inspected. The companion bibliography contains full author metadata for the 29 selected records.','body'),
          para('Read first: CureWM, FIERCE, AD-WM, PPGuide, Hide-and-Seek, CriticHack, and FAIL-Detect. Then use the strand-specific references below.','body'),
          para('Zotero collection: DML — Action Sensitivity Literature. Imports include tags, review notes and linked PDFs; a linked PDF is not a downloaded local attachment. Eleven additional screened references remain in this report and the structured catalog.','small')]

groups=[('monitoring','Failure monitoring and prospective risk'),('critics','Action critics, rewards and verification'),
        ('evaluation','Decision-aware and counterfactual evaluation'),('infrastructure','Implementation foundations')]
number=0
for category,heading in groups:
    first_card = True
    for r in catalog['records']:
        if r['category'] != category: continue
        number += 1
        authors=', '.join(r['authors'][:3])+(' et al.' if len(r['authors'])>3 else '')
        status=('READ FIRST / ' if r['read_first'] else '')+('IN ZOTERO' if r['selected_for_zotero'] else 'ADDITIONAL CONTEXT')
        card=([para(heading,'h1')] if first_card else []) + [para(f'{number:02d}  {r["title"]}','card_title'),
              para(authors+' | '+str(r['year'])+' | '+r['venue'],'small'),
              para(status,'label'),para(r['annotation']),
              para('Reading depth: '+r['reading_depth'],'small')]
        if r['evidence']:
            card.append(para('Evidence: '+'; '.join(r['evidence']),'small'))
        links='[Primary source]('+r['url']+')'
        if r.get('pdf_url'): links+='  |  [PDF]('+r['pdf_url']+')'
        if r.get('code_url'): links+='  |  [Code or project repository]('+r['code_url']+')'
        card += [para(links,'small'),Spacer(1,13)]
        story.append(KeepTogether(card))
        first_card = False

story += [para('Search and interpretation limits','h1'),
          para('The review used primary papers, official proceedings, author pages and repositories. It combined targeted searches with citation tracing around the proposal, across failure monitoring, action verification, robot rewards, world models and decision-aware evaluation. The 40 entries document the assessed set, not an exhaustive database search. Claims of priority require a further focused search once the exact contribution and results are fixed.'),
          para('No reported experiment was independently reproduced. Full-text inspection does not imply a complete proof audit, a verified implementation, or endorsement of every claim. Recent preprints are important overlap signals but should be treated according to their publication status. Search cutoff: October 16, 2026.')]

def page(canvas,doc):
    canvas.saveState()
    w,h=doc.pagesize
    canvas.setStrokeColor(colors.HexColor('#D5E1E6'))
    canvas.line(54,43,w-54,43)
    canvas.setFont('Arial',8)
    canvas.setFillColor(gray)
    canvas.drawString(54,30,'DML  /  Literature review  /  16 October 2026')
    canvas.drawRightString(w-54,30,str(doc.page))
    if doc.page>1:
        canvas.setFont('Arial',7.5)
        canvas.drawString(54,h-29,'ROBOT FAILURE DETECTION AND ACTION SELECTION')
    canvas.restoreState()

class ReviewDoc(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name in ('h1', 'card_title'):
            key = 'outline-' + str(getattr(self,'outline_count',0))
            self.outline_count = getattr(self,'outline_count',0)+1
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(flowable.getPlainText(),key,level=0 if flowable.style.name=='h1' else 1,closed=False)

doc=ReviewDoc(str(OUT), pagesize=(612,792),rightMargin=54,leftMargin=54,topMargin=50,bottomMargin=58,
                      title=content['title'],author='DML research review',subject='Literature and contribution assessment')
doc.build(story,onFirstPage=page,onLaterPages=page)
print(str(OUT))
