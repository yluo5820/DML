import { drawBranches } from './branching.mjs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { Presentation, PresentationFile } from '@oai/artifact-tool';
import { fileURLToPath } from 'node:url';
const AUTHOR_DIR=path.dirname(fileURLToPath(import.meta.url));
const ROOT=process.env.DML_SOURCE_ROOT || path.resolve(AUTHOR_DIR,'../../..');
const DIR=process.env.DML_BUILD_DIR || path.join(ROOT,'runs/final-presentation-v4-rebuild');
const SKILL=process.env.PRESENTATION_SKILL_ROOT;
if(!SKILL) throw new Error('Set PRESENTATION_SKILL_ROOT to the Codex presentations skill directory');
const { defineLayoutSlot, fillLayoutSlot, addSlideNumber } = await import(path.join(SKILL,'container_tools/native_layout_slots.mjs'));
const { makeSpeakerNotesParagraphs, makeNativeBulletParagraphs, resolvePresentationFont } = await import(path.join(SKILL,'container_tools/artifact_tool_utils.mjs'));
const FIG=process.env.DML_FIGURE_DIR || path.resolve(AUTHOR_DIR,'../figures-v4');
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
const titleSlot=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:64,top:48,width:1152,height:58},style:{typeface:font,fontSize:'32pt',bold:true,color:C.ink,insets:0,autoFit:'none'}});
const subtitleSlot=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:{left:64,top:114,width:1152,height:52},style:{typeface:font,fontSize:'20pt',color:C.muted,insets:0,autoFit:'none'}});
const closingLayout=p.layouts.add('DML closing');closingLayout.setParentLayoutId(master.id);
const closingTitle=defineLayoutSlot(closingLayout,{name:'Title',type:'title',index:0,position:{left:64,top:48,width:1152,height:58},style:{typeface:font,fontSize:'32pt',bold:true,color:C.ink,insets:0,autoFit:'none'}});
function page(entry,subtitle=entry.subtitle){const s=p.slides.add({layoutId:subtitle?layout.id:closingLayout.id});s.background.fill=C.white;fillLayoutSlot(s,subtitle?titleSlot:closingTitle,entry.title);if(subtitle)fillLayoutSlot(s,subtitleSlot,subtitle);return s;}
function notes(s,e){s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:e.cues,sources:e.sources});}
function panelHeading(s,text,x,y,w){tx(s,'Panel heading',text,x,y,w,40,24,C.ink,true);}
function table(s,values,x,y,width,height,colwidths,size=18,padding=10){const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width,height,values,columnWidths:colwidths});
 t.borders.assign({style:'solid',fill:C.grid,width:1});
 for(let r=0;r<values.length;r++){t.rows[r].height=height/values.length;for(let c=0;c<values[0].length;c++){const cell=t.getCell(r,c);cell.fill=r===0?C.light:C.white;cell.text.style={typeface:font,fontSize:size+'pt',color:C.ink,bold:r===0,alignment:c===0||!values.slice(1).every(row=>/^[−+\d%.,—\s]+$/.test(String(row[c])))?'left':'right',verticalAlignment:'middle',insets:padding,autoFit:'none'};}}return t;}
async function fig(s,name,file,crop,x,y,w,h){const b=await fs.readFile(file); const blob=b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength); s.images.add({blob,contentType:'image/png',alt:name,fit:'contain',crop,position:{left:x,top:y,width:w,height:h}});}
function pairCurves(s,x,y,w,h,bend=false){
 curve(s,'Nominal path',x,y,w,h,C.nominal,[{moveTo:{x:0,y:h*.7}},{cubicBezTo:{x1:w*.3,y1:h*.7,x2:w*.7,y2:h*.7,x:w,y:h*.7}}],3);
 curve(s,bend?'Path bend':'Endpoint shift',x,y,w,h,bend?C.purple:C.teal,[{moveTo:{x:0,y:h*.7}},{cubicBezTo:{x1:w*.3,y1:bend?-h*.15:h*.7,x2:w*.65,y2:bend?-h*.15:h*.05,x:w,y:bend?h*.7:h*.05}}],5);
 dot(s,'Initial state',x,y+h*.7,6,C.ink);dot(s,'Nominal endpoint',x+w,y+h*.7,6,C.nominal);dot(s,'Refined endpoint',x+w,y+(bend?h*.7:h*.05),7,bend?C.purple:C.teal);
}
for(const e of slides){let s;const n=e.number;
 if(n===1){
  s=p.slides.add();s.background.fill=C.white;
  tx(s,'Kicker','DML final project',64,78,1100,40,18,C.muted);
  tx(s,'Title',e.title,64,245,1160,100,40,C.ink,true);
  tx(s,'Subtitle',e.subtitle,64,361,1152,120,26,C.ink);
  const date=tx(s,'Date','December 7, 2026',64,626,1100,30,16,C.muted);date.text.italic=true;
  notes(s,e);continue;
 }
 s=page(e);
 if(e.kind==='backup')tx(s,'Appendix label','Discussion',64,17,200,22,11,C.muted);
 switch(n){
 case 2:
  tx(s,'Risk across episodes','Across episodes',64,207,550,46,23,C.ink,true);
  tx(s,'Risk metric','0.648 AUROC',64,274,550,83,39,C.blue,true);
  tx(s,'Risk interpretation','The detector tended to assign higher risk to episodes that ended in failure.',64,385,524,128,23,C.ink);
  tx(s,'Actions within a state','Within each episode',667,207,540,46,23,C.ink,true);
  tx(s,'Selection metric','0 choices changed',667,274,550,83,39,C.teal,true);
  tx(s,'Tie mechanism','The detector only saw the state. All three actions tied, so we kept the original in all 1,024 episodes.',667,385,532,164,23,C.ink);
  break;
 case 3:
  drawBranches(s,{tx,curve,line,dot,arrow,C});
  tx(s,'Paired comparison','The scorer chooses first. Replaying every branch lets us compare its choice with the original.',64,616,1152,65,19,C.muted);
  break;
 case 4:
  await fig(s,'Can motion-family comparison',FIG+'/h3-motion-transfer.png',undefined,64,188,1152,428);
  tx(s,'Interpretation','Selecting with rollout outcomes gained 8.3 points over the policy on pulses and 3.5 on bends.',64,625,1152,63,18,C.muted);
  break;
 case 5:
  await fig(s,'Policy proposal outcomes and selection',FIG+'/actor-bank-diagnostic.png',undefined,64,188,1152,400);
  tx(s,'Observed opportunity','Choosing with rollout outcomes gained only 0.9 percentage points over the native critic.',64,585,1152,78,21,C.ink);
  tx(s,'Diagnostic explanation','* Choose a proposal on half the rollouts and test it on the other half.',64,663,1110,28,15,C.muted);
  break;
 case 6:
  tx(s,'Endpoint heading','Shift the endpoint',72,201,532,45,24,C.ink,true);
  tx(s,'Path heading','Bend the approach',693,201,510,45,24,C.ink,true);
  pairCurves(s,102,278,420,144,false);
  pairCurves(s,723,278,420,144,true);
  tx(s,'Shift description','The end-effector target moves to one side.',72,423,518,85,21,C.ink);
  tx(s,'Bend description','The path deviates midway and returns to the original target.',693,423,515,105,21,C.ink);
  line(s,'Original path legend key',77,555,60,1,C.nominal,3);
  tx(s,'Original path legend','Policy reference path',151,537,780,44,18,C.muted);
  tx(s,'Planner output','GTDynamics fits a joint trajectory. We convert it to commands for the original controller.',72,604,1136,72,21,C.ink);
  break;
 case 7:
  tx(s,'Illustrative outcomes','Suppose the original succeeds in 7 of 8 trials and the candidate in 6.',64,201,1152,88,25,C.ink);
  panelHeading(s,'Predict task success',64,340,535);
  panelHeading(s,'Predict gain over the policy',649,340,565);
  tx(s,'Absolute label','6 / 8 = 75%',64,413,525,96,37,C.blue,true);
  tx(s,'Relative label','(6 − 7) / 8 = −12.5 pp',649,413,575,96,35,C.teal,true);
  tx(s,'How the target changes the choice','The second model learns how much success changes when we switch. It keeps the original action unless it predicts a gain.',64,565,1152,100,23,C.ink);
  break;
 case 8:
  await fig(s,'Success after ranking or keeping the original policy action',FIG+'/fresh64-relative-comparison.png',undefined,64,171,1152,395);
  tx(s,'Change from the original policy','Ranking by predicted gain changed the action at 53 of 64 states. It produced six fewer successes in 512 paired trials.',64,570,1140,93,22,C.ink);
  break;
 case 9:
  await fig(s,'Task success as the available candidate set grows',FIG+'/candidate-set-size.png',undefined,64,166,1152,445);
  tx(s,'Candidate count clarification','The first two entries execute the same commands. After that, we add endpoint shifts and path bends.',64,596,1152,53,18,C.ink);
  tx(s,'Outcome-based row','* Select on half the rollouts and evaluate on the other half.',64,655,1152,35,15,C.muted);
  break;
 case 10:
  tx(s,'First conclusion','What the policy offered',64,148,1152,59,28,C.ink,true);
  tx(s,'First finding','In the square-nut task, all 32 policy proposals gave the same observed outcome at 101 of 128 states.',64,217,1125,108,24,C.ink);
  tx(s,'Second conclusion','What the scorer could rank',64,350,1152,60,28,C.ink,true);
  tx(s,'Second finding','In the can task, object-centered scoring helped on lateral pulses. The same scorer lost its lead on held-out S-bends.',64,419,1125,112,24,C.ink);
  tx(s,'Next test','We would train one scorer on pulses and another on pulses and bends, then test both on the same candidates.',64,586,1142,99,22,C.teal);
  break;
 case 11:{
  const vals=[['Method','Success'],['Original policy','85.7%'],['Predict gain over the policy','84.6%'],['Predict task success','84.2%'],['Mulligan critic','83.4%'],['Foresight reconstruction','81.6%'],['FIERCE-inspired','83.8%'],['Uniform random choice (expected)','83.5%'],['Select on separate rollouts*','88.1%'],['Select in hindsight*','89.5%']];
  table(s,vals,130,187,1020,425,[760,260],18,4);
  tx(s,'Diagnostic explanation','* Both rows use rollout outcomes. Hindsight uses the same trials to choose and evaluate the action.',130,644,1020,54,17,C.muted);
  break;}
 case 12:
  table(s,[['Search method','Score calls','Task success'],['Original policy','1','56.1%'],['Fixed grid','5','68.0%'],['Evenly spaced grid','37','70.1%'],['Cross-entropy method (CEM)','37','70.3%']],96,209,1088,310,[580,250,258],23);
  tx(s,'Equal budget comparison','At 37 evaluations, adaptive search and an evenly spaced grid finished 0.2 percentage points apart.',96,548,1088,101,24,C.ink);
  tx(s,'Scalar scope','We used the same scorer and the same 64 starting states for every method.',96,658,1088,32,18,C.muted);
  break;
 }
 notes(s,e);
}
await fs.mkdir(DIR+'/.private/render',{recursive:true});
await (await PresentationFile.exportPptx(p)).save(DIR+'/.private/candidate.pptx');
for(let i=0;i<p.slides.items.length;i++){
 const png=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(DIR+'/.private/render/slide-'+(i+1)+'.png',new Uint8Array(await png.arrayBuffer()));
}
await fs.writeFile(DIR+'/.private/authoring.json',JSON.stringify({slide_count:p.slides.items.length,core:10,backup:2,font,core_duration:slides.filter(x=>x.kind==='core').reduce((a,b)=>a+b.duration_seconds,0),image_figures:[4,5,8,9],editable_tables:[11,12]},null,2));
console.log(JSON.stringify({pptx:DIR+'/.private/candidate.pptx',slides:p.slides.items.length,font}));
