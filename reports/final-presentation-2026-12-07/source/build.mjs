import fs from 'node:fs/promises';
import path from 'node:path';
import { Presentation, PresentationFile } from '@oai/artifact-tool';
import { fileURLToPath } from 'node:url';
const AUTHOR_DIR=path.dirname(fileURLToPath(import.meta.url));
const ROOT=process.env.DML_SOURCE_ROOT || path.resolve(AUTHOR_DIR,'../../..');
const DIR=process.env.DML_BUILD_DIR || path.join(ROOT,'runs/final-presentation-rebuild');
const SKILL=process.env.PRESENTATION_SKILL_ROOT;
if(!SKILL) throw new Error('Set PRESENTATION_SKILL_ROOT to the Codex presentations skill directory');
const { defineLayoutSlot, fillLayoutSlot, addSlideNumber } = await import(path.join(SKILL,'container_tools/native_layout_slots.mjs'));
const { makeSpeakerNotesParagraphs, makeNativeBulletParagraphs, resolvePresentationFont } = await import(path.join(SKILL,'container_tools/artifact_tool_utils.mjs'));
const FIG=ROOT+'/reports/final-presentation-2026-12-07/figures';
const content=JSON.parse(await fs.readFile(AUTHOR_DIR+'/content.json','utf8'));
const slides=Array.isArray(content)?content:content.slides;
const C={ink:'#26394C',muted:'#637181',teal:'#00857E',blue:'#4474B4',amber:'#AD6C27',purple:'#8662A4',grid:'#DCE5EC',light:'#F2F6F8',white:'#FFFFFF',nominal:'#53677C'};
const font=resolvePresentationFont({fontFamily:'Arial'});
const p=Presentation.create({slideSize:{width:1280,height:720}});p.theme.defaultFont=font;
const noLine={style:'solid',fill:'none',width:0};
function tx(s,name,text,x,y,w,h,size=22,color=C.ink,bold=false,align='left'){
 const a=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:noLine});
 a.text=text;a.text.style={typeface:font,fontSize:size+'pt',color,bold,alignment:align,verticalAlignment:'top',autoFit:'none',wrap:'square',insets:0};return a;
}
function rect(s,name,x,y,w,h,fill,lineFill='none',width=0){return s.shapes.add({geometry:'rect',name,position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:lineFill,width}});}
function dot(s,name,x,y,r,fill){return s.shapes.add({geometry:'ellipse',name,position:{left:x-r,top:y-r,width:r*2,height:r*2},fill,line:noLine});}
function line(s,name,x,y,w,h,color=C.grid,width=2){return s.shapes.add({geometry:'line',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:color,width}});}
function arrow(s,x,y,w,color=C.muted){return s.shapes.add({geometry:'rightArrow',name:'Flow arrow',position:{left:x,top:y,width:w,height:20},fill:color,line:noLine});}
function curve(s,name,x,y,w,h,color,points,width=4){return s.shapes.add({geometry:'custom',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:color,width},customPaths:[{width:w,height:h,commands:points}]});}
function bullets(s,items,x,y,w,h,size=22){const a=tx(s,'Body', '',x,y,w,h,size);a.text=makeNativeBulletParagraphs(items,{marginLeftPoints:22.5,hangingPoints:13.5,spaceAfterPoints:12});a.text.style={typeface:font,fontSize:size+'pt',color:C.ink,insets:0,autoFit:'none'};return a;}
const master=p.masters.add('DML body master');
addSlideNumber(master,{position:{left:1190,top:676,width:35,height:20},style:{typeface:font,fontSize:'10pt',color:C.muted,alignment:'right',insets:0}});
const layout=p.layouts.add('DML body');layout.setParentLayoutId(master.id);
const titleSlot=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:64,top:42,width:1152,height:58},style:{typeface:font,fontSize:'32pt',bold:true,color:C.ink,insets:0,autoFit:'none'}});
const subtitleSlot=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:{left:64,top:109,width:1152,height:52},style:{typeface:font,fontSize:'18pt',color:C.muted,insets:0,autoFit:'none'}});
const footerSlot=defineLayoutSlot(layout,{name:'Source footnote',type:'body',index:2,position:{left:64,top:672,width:1100,height:28},style:{typeface:font,fontSize:'10pt',color:C.muted,insets:0,autoFit:'none'}});
function page(entry,subtitle=entry.subtitle){const s=p.slides.add({layoutId:layout.id});s.background.fill=C.white;fillLayoutSlot(s,titleSlot,entry.title);fillLayoutSlot(s,subtitleSlot,subtitle||'');return s;}
function foot(s,text){fillLayoutSlot(s,footerSlot,text);}
function notes(s,e){s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:e.cues,sources:e.sources});}
function panelHeading(s,text,x,y,w){tx(s,'Panel heading',text,x,y,w,36,23,C.ink,true);line(s,'Panel divider',x,y+44,w,1,C.grid,1);}
function table(s,values,x,y,width,height,colwidths,size=18){const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width,height,values,columnWidths:colwidths});
 t.borders.assign({style:'solid',fill:C.grid,width:1});
 for(let r=0;r<values.length;r++){t.rows[r].height=height/values.length;for(let c=0;c<values[0].length;c++){const cell=t.getCell(r,c);cell.fill=r===0?C.ink:(r%2?C.white:C.light);cell.text.style={typeface:font,fontSize:size+'pt',color:r===0?C.white:C.ink,bold:r===0,alignment:c===0||!values.slice(1).every(row=>/^[−+\d%.,—\s]+$/.test(String(row[c])))?'left':'right',verticalAlignment:'middle',insets:10,autoFit:'none'};}}return t;}
async function fig(s,name,file,crop,x,y,w,h){const b=await fs.readFile(file); const blob=b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength); s.images.add({blob,contentType:'image/png',alt:name,fit:'contain',crop,position:{left:x,top:y,width:w,height:h}});}
function pairCurves(s,x,y,w,h,bend=false){
 curve(s,'Nominal path',x,y,w,h,C.nominal,[{moveTo:{x:0,y:h*.7}},{cubicBezTo:{x1:w*.3,y1:h*.7,x2:w*.7,y2:h*.7,x:w,y:h*.7}}],3);
 curve(s,bend?'Path bend':'Endpoint shift',x,y,w,h,bend?C.purple:C.teal,[{moveTo:{x:0,y:h*.7}},{cubicBezTo:{x1:w*.3,y1:bend?-h*.15:h*.7,x2:w*.65,y2:bend?-h*.15:h*.05,x:w,y:bend?h*.7:h*.05}}],5);
 dot(s,'Initial state',x,y+h*.7,6,C.ink);dot(s,'Nominal endpoint',x+w,y+h*.7,6,C.nominal);dot(s,'Refined endpoint',x+w,y+(bend?h*.7:h*.05),7,bend?C.purple:C.teal);
}
for(const e of slides){let s;const n=e.number;
 if(n===1){s=p.slides.add();s.background.fill=C.white;tx(s,'Kicker','DML final project',64,70,1100,40,18,C.muted);tx(s,'Title','Policy-centered\naction refinement',64,175,1140,180,44,C.ink,true);tx(s,'Subtitle','When does learned evaluation help a robot\nchoose a better motion?',64,400,1120,108,26);tx(s,'Date','December 7, 2026',64,620,1000,30,17,C.muted);notes(s,e);continue;}
 s=page(e);
 if(e.kind==='backup')tx(s,'Appendix label','Backup',64,14,220,22,11,C.muted);
 switch(n){
 case 2:
  panelHeading(s,'Failure prediction',64,190,530);panelHeading(s,'Action selection',686,190,530);
  tx(s,'Alarm question','Will this rollout fail?',64,260,530,70,29,C.ink,true);
  tx(s,'Selection question','Which motion should we take?',686,260,530,70,29,C.ink,true);
  tx(s,'Alarm description','One risk estimate for the current situation',64,348,480,85,23,C.muted);
  tx(s,'Selection description','Compare the consequences of different motions',686,348,480,85,23,C.muted);
  tx(s,'Alarm limit','A history-only score ties across candidates',64,505,500,80,23,C.blue);
  tx(s,'Selection requirement','Action sensitivity makes comparison possible, but does not guarantee useful ordering',686,493,500,130,23,C.teal);
  foot(s,'Source: DML seven-score studies and research agenda');break;
 case 3:
  tx(s,'Stage one','1   Original policy',64,190,300,40,22,C.ink,true);tx(s,'Stage two','2   Decision state',435,190,330,40,22,C.ink,true);tx(s,'Stage three','3   Paired continuations',835,190,381,40,22,C.ink,true);
  curve(s,'Original rollout',75,280,260,175,C.nominal,[{moveTo:{x:0,y:130}},{cubicBezTo:{x1:50,y1:140,x2:140,y2:45,x:260,y:45}}],5);dot(s,'Snapshot',340,325,10,C.teal);arrow(s,370,315,40);
  const ys=[265,345,425];const colors=[C.teal,C.blue,C.purple];for(let i=0;i<3;i++){line(s,'Candidate motion',470,ys[i],190,1,colors[i],5);tx(s,'Candidate label','Motion '+String.fromCharCode(65+i),470,ys[i]+13,230,35,18,colors[i]);arrow(s,730,ys[i]-10,48,colors[i]);curve(s,'Continuation '+i,825,ys[i]-28,285,65,colors[i],[{moveTo:{x:0,y:30}},{cubicBezTo:{x1:85,y1:0,x2:200,y2:60,x:285,y:30}}],3);dot(s,'Terminal outcome '+i,1125,ys[i]+2,8,colors[i]);}
  tx(s,'Common continuation','Frozen policy resumes',835,505,370,40,21,C.ink,true);
  tx(s,'Experimental unit','Evaluate all candidates from the same snapshot. Deploy only the selected motion.',64,562,1152,63,23,C.ink);
  foot(s,'Can: diffusion policy. Square-Narrow: native Mulligan controller. Futures remain nested within source states. Schematic.');break;
 case 4:
  await fig(s,'Prepared Can motion-family comparison',FIG+'/h3-motion-transfer.png',{left:0,top:.18,right:0,bottom:.10},24,174,1232,464);
  foot(s,'Source: H3 fresh 128-episode Can replication. Candidate opportunity also changed, so the gap does not isolate scorer transfer.');break;
 case 5:
  await fig(s,'Prepared full actor-bank diagnostic',FIG+'/actor-bank-diagnostic.png',{left:0,top:.18,right:0,bottom:.21},24,174,1232,417);
  tx(s,'Observed opportunity','101 / 128 states: identical observed outcomes across the entire bank',64,605,1150,36,22,C.ink,true);
  foot(s,'* Outcome-informed selection is unavailable at deployment. Source: DML full actor-bank diagnostic.');break;
 case 6:
  panelHeading(s,'Shift the endpoint',64,186,530);panelHeading(s,'Bend the path',686,186,530);
  pairCurves(s,100,278,420,160,false);pairCurves(s,720,278,420,160,true);
  tx(s,'Endpoint explanation','Change where the short motion ends',64,450,530,50,21,C.teal);tx(s,'Bend explanation','Return to the nominal planned endpoint',686,450,530,50,21,C.purple);
  const labels=['Desired short motion','GTDynamics reference','Controller commands'];for(let i=0;i<3;i++){rect(s,'Planner step',64+i*405,540,340,62,C.light);tx(s,'Planner label',labels[i],80+i*405,554,308,40,21,C.ink,true,'center');if(i<2)arrow(s,420+i*405,561,37,C.muted);}
  foot(s,'Six commands over 0.3 s. Translation only. Fixed bank of 18 logical slots. Schematics show intended profiles, not measured trajectories.');break;
 case 7:
  panelHeading(s,'Relative-improvement head',64,190,530);panelHeading(s,'Matched absolute head',686,190,530);
  tx(s,'Relative input','Candidate features\nminus nominal features',64,275,530,100,27,C.teal,true);
  tx(s,'Absolute input','Candidate features',686,275,530,80,27,C.blue,true);
  tx(s,'Relative target','Target: paired change in success',64,414,530,75,24);tx(s,'Absolute target','Target: absolute success',686,414,530,75,24);
  tx(s,'Training split','Same predicted visual features and development data',64,555,1150,40,25,C.ink,true);
  tx(s,'Fresh test','40 prior sources for fitting     64 disjoint sources for the fresh test',64,604,1150,40,20,C.muted);
  foot(s,'Source: DML relative-refinement training protocol. Frozen feature predictor. Small ridge-linear heads with source-held-out regularization.');break;
 case 8:
  await fig(s,'Prepared fresh64 comparison',FIG+'/fresh64-relative-comparison.png',{left:0,top:.19,right:0,bottom:.272},24,184,1232,350);
  tx(s,'Rescues and losses','14 rescues     20 lost successes',64,551,1152,58,30,C.ink,true);
  tx(s,'Primary result','Relative vs nominal: −1.17 pp, with no established advantage',64,612,1152,38,22,C.teal,true);
  foot(s,'Source: verified fresh64 comparison. Rescue/loss counts refer to 512 paired source–future outcomes, not 512 independent sources.');break;
 case 9:
  await fig(s,'Prepared candidate-size curve',ROOT+'/reports/candidate-set-size-fresh64-2026-12-07/candidate-size-curve.png',{left:0,top:.12,right:0,bottom:.10},30,167,1220,466);
  foot(s,'Same 64 sources. Original three selectors only. K=2 contains nominal plus its duplicate. Extra futures and subset orders are nested.');break;
 case 10:{
  const rows=[['A useful restricted case','Can familiar motions support better selection. The advantage shrinks on held-out shapes.'],['Opportunity and ordering','The actor bank often has identical observed outcomes. On variable states, learned ordering is weak.'],['A fresh test of a remedy','Relative targets and more candidates did not establish a fresh selection benefit.']];
  rows.forEach((r,i)=>{const y=195+i*145;tx(s,'Evidence number',String(i+1),64,y,65,75,40,C.teal,true);tx(s,'Panel heading',r[0],150,y,1050,40,24,C.ink,true);tx(s,'Evidence interpretation',r[1],150,y+47,1030,76,23,C.muted);});
  foot(s,'Separate experiments and cohorts. These results leave representation, training support, supervision and continuation effects unresolved.');break;}
 case 11:
  tx(s,'Closing idea','Evaluate the candidate generator\nand evaluator together',64,205,1150,140,37,C.ink,true);
  tx(s,'Contribution','A controlled way to test when a policy refinement helps',64,400,1080,80,26,C.teal);
  tx(s,'Next question','Next question: does matched motion-family training improve fresh-state action ordering?',64,525,1110,98,24,C.muted);
  foot(s,'DML final project. Backup slides follow for discussion. No additional experiment is part of this conclusion.');break;
 case 12:
  table(s,[['Cohort','Nominal','Foresight','Privileged'],['Old 32 sources','69.14%','70.70%','78.91%'],['Fresh 64 sources','85.74%','81.64%','88.09%']],64,191,1152,205,[468,228,228,228],22);
  bullets(s,['The old learned gain was already inconclusive','78.91% used outcome labels and was never deployable','The new relative head has its first fresh test here'],64,438,1120,185,23);
  foot(s,'Distinct cohorts, reported separately. Different nominal rates do not establish a randomized change in difficulty.');break;
 case 13:
  table(s,[['Reference','What runs in our study'],['Mulligan','Released actor and native min-Q critic'],['Foresight reconstruction','Visual future-feature prediction and causal risk readout'],['FIERCE-inspired','Risk/progress adaptation with shared trainable features']],64,188,1152,316,[340,812],22);
  tx(s,'Scope','Different inputs, targets and training histories limit causal comparisons between paradigms',64,548,1120,95,24,C.muted);
  foot(s,'Source: DML paper-baselines implementation report. These are not three full end-to-end reproductions of published benchmark results.');break;
 case 14:
  panelHeading(s,'Timing on Square-Narrow',64,190,530);panelHeading(s,'Data allocation on Can',686,190,530);
  tx(s,'Timing population','128 new episode pairs',64,260,530,42,24,C.ink,true);
  tx(s,'Timing effect','Privileged gain over nominal\nStep 36: +0.39 pp\nStep 60: +0.78 pp',64,333,520,168,24);
  tx(s,'H2 population','64 fresh sources',686,260,530,42,24,C.ink,true);
  tx(s,'H2 effect','24,000-transition cap\n1 action per state: 56.25%\n3 actions per state: 53.13%',686,333,520,168,24);
  tx(s,'Timing conclusion','Earlier intervention did not establish more opportunity',64,543,510,83,22,C.teal);
  tx(s,'H2 conclusion','More branches did not establish a benefit at this cap',686,543,510,83,22,C.teal);
  foot(s,'Sources: teammate timing and H2 matched-budget studies. Different tasks and cohorts. Uncertainty and allocation details are in notes.');break;
 case 15:
  table(s,[['Selector','Score queries','Success'],['Nominal','—','56.05%'],['Fixed grid','5','67.97%'],['Uniform search','37','70.12%'],['CEM search','37','70.31%']],64,188,1152,320,[600,276,276],22);
  tx(s,'Equal budget result','CEM vs equal-budget uniform: +0.20 pp',64,543,1130,50,28,C.teal,true);
  tx(s,'Search interpretation','Useful corrections, without an established adaptive-search advantage',64,605,1120,45,21,C.muted);
  foot(s,'Source: continuous Can correction study. 64 fresh sources, eight futures, one scalar action correction. Separate from the GTDynamics bank.');break;
 case 16:{
  const data=e.bullets.map(v=>v.split('|').map(t=>t.trim()));
  if(data[0][0].toLowerCase()!=='method')data.unshift(['Method','Union','Endpoint','Path bend']);
  table(s,data,64,181,1152,440,[510,214,214,214],17);
  foot(s,'Source: verified fresh64 comparison. All rates use 64 source states and eight paired futures. Privileged and hindsight rows use outcome labels.');break;}
 case 17:
  panelHeading(s,'Paired evaluation',64,190,530);panelHeading(s,'Verification',686,190,530);
  bullets(s,['Average futures within each source','Retain early successes in utility','Privileged diagnostic: select on one future half, evaluate on the other'],64,266,530,310,23);
  bullets(s,['Frozen models and pre-action choices','Recorded commands, replay and order checks','Independent source-level statistics'],686,266,530,310,23);
  tx(s,'Audit boundary','Teammate H3: committed outcome arithmetic checked independently; external raw execution not recertified',64,584,1140,66,19,C.muted);
  foot(s,'Source: original study audits and integration review. Privileged cross-evaluation is a finite-label diagnostic, not a true oracle.');break;
 case 18:
  const future=[['Training support','Keep the bank fixed. Match training exposure across motion families.'],['Adaptive refinement','Compare score-guided search with equal-budget nonadaptive coverage.'],['Learned factors','Explore learned costs inside planning while retaining the policy as an anchor.']];
  future.forEach((r,i)=>{const y=197+i*144;tx(s,'Panel heading',r[0],64,y,340,42,25,C.teal,true);tx(s,'Future direction',r[1],450,y,740,95,24,C.ink);});
  foot(s,'Future directions only. Current evidence does not establish contact-rich planning, full action-chunk optimization or task transfer.');break;
 default:bullets(s,e.bullets,64,200,1152,420,24);foot(s,'DML verified research reports');
 }
 notes(s,e);
}
await fs.mkdir(DIR+'/.private/render',{recursive:true});
await (await PresentationFile.exportPptx(p)).save(DIR+'/.private/candidate.pptx');
for(let i=0;i<p.slides.items.length;i++){
 const png=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(DIR+'/.private/render/slide-'+(i+1)+'.png',new Uint8Array(await png.arrayBuffer()));
}
await fs.writeFile(DIR+'/.private/authoring.json',JSON.stringify({slide_count:p.slides.items.length,core:11,backup:p.slides.items.length-11,font,core_duration:slides.filter(x=>x.kind==='core').reduce((a,b)=>a+b.duration_seconds,0),image_figures:[4,5,8,9],editable_tables:[12,13,15,16]},null,2));
console.log(JSON.stringify({pptx:DIR+'/.private/candidate.pptx',slides:p.slides.items.length,font}));
