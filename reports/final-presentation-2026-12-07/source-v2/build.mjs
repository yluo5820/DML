import fs from 'node:fs/promises';
import path from 'node:path';
import { Presentation, PresentationFile } from '@oai/artifact-tool';
import { fileURLToPath } from 'node:url';
const AUTHOR_DIR=path.dirname(fileURLToPath(import.meta.url));
const ROOT=process.env.DML_SOURCE_ROOT || path.resolve(AUTHOR_DIR,'../../..');
const DIR=process.env.DML_BUILD_DIR || path.join(ROOT,'runs/final-presentation-v2-rebuild');
const SKILL=process.env.PRESENTATION_SKILL_ROOT;
if(!SKILL) throw new Error('Set PRESENTATION_SKILL_ROOT to the Codex presentations skill directory');
const { defineLayoutSlot, fillLayoutSlot, addSlideNumber } = await import(path.join(SKILL,'container_tools/native_layout_slots.mjs'));
const { makeSpeakerNotesParagraphs, makeNativeBulletParagraphs, resolvePresentationFont } = await import(path.join(SKILL,'container_tools/artifact_tool_utils.mjs'));
const FIG=process.env.DML_FIGURE_DIR || path.resolve(AUTHOR_DIR,'../figures-v2');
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
  tx(s,'Title','Refining a learned policy',64,220,1152,100,44,C.ink,true);
  tx(s,'Subtitle','Can failure prediction help us\nchoose a better motion?',64,370,1100,130,29,C.ink);
  const date=tx(s,'Date','December 7, 2026',64,626,1100,30,16,C.muted);date.text.italic=true;
  notes(s,e);continue;
 }
 s=page(e);
 if(e.kind==='backup')tx(s,'Appendix label','Discussion',64,17,200,22,11,C.muted);
 switch(n){
 case 2:
  panelHeading(s,'Predicting failure',64,214,530);panelHeading(s,'Choosing an action',686,214,530);
  tx(s,'Prediction question','Will this rollout fail?',64,292,530,85,29,C.ink,true);
  tx(s,'Selection question','Which motion is better?',686,292,530,85,29,C.ink,true);
  tx(s,'Prediction description','A warning about the current situation',64,404,490,100,24,C.muted);
  tx(s,'Selection description','A comparison of what different actions would do',686,404,510,100,24,C.muted);
  tx(s,'Main question','Our test is whether the chosen motion improves task success.',64,577,1135,75,24,C.teal);
  break;
 case 3:{
  tx(s,'Stage one','Follow the policy',64,210,300,40,23,C.ink,true);
  tx(s,'Stage two','Score the alternatives',435,210,350,40,23,C.ink,true);
  tx(s,'Stage three','Continue the task',835,210,381,40,23,C.ink,true);
  curve(s,'Original rollout',75,298,260,175,C.nominal,[{moveTo:{x:0,y:130}},{cubicBezTo:{x1:50,y1:140,x2:140,y2:45,x:260,y:45}}],5);
  dot(s,'Saved state',340,343,9,C.teal);arrow(s,370,333,40);
  const ys=[290,375,460], colors=[C.teal,C.blue,C.purple];
  for(let i=0;i<3;i++){
   line(s,'Candidate motion '+i,470,ys[i],190,1,colors[i],5);
   tx(s,'Candidate label','Motion '+String.fromCharCode(65+i),470,ys[i]+13,230,35,18,colors[i]);
   arrow(s,730,ys[i]-10,48,colors[i]);
   curve(s,'Continuation '+i,825,ys[i]-28,285,65,colors[i],[{moveTo:{x:0,y:30}},{cubicBezTo:{x1:85,y1:0,x2:200,y2:60,x:285,y:30}}],3);
   dot(s,'Terminal outcome '+i,1125,ys[i]+2,8,colors[i]);
  }
  tx(s,'Saved state label','Save the robot state',100,512,300,38,20,C.muted);
  tx(s,'Outcome label','Success or failure',835,539,370,38,20,C.muted);
  tx(s,'Comparison explanation','We test every alternative from the same state. The robot would execute only one.',64,609,1150,65,22,C.ink);
  break;}
 case 4:
  await fig(s,'Can motion-family comparison',FIG+'/h3-motion-transfer.png',undefined,64,188,1152,428);
  tx(s,'Interpretation','The new motions also showed less room for improvement.',64,639,1152,36,20,C.muted);
  break;
 case 5:
  await fig(s,'Policy proposal outcomes and selection',FIG+'/actor-bank-diagnostic.png',undefined,64,188,1152,400);
  tx(s,'Observed opportunity','In 101 of 128 states, every tested motion had the same outcome.',64,609,1152,43,24,C.ink,true);
  tx(s,'Diagnostic explanation','* Uses rollout outcomes, so it is only a diagnostic.',64,663,1110,28,15,C.muted);
  break;
 case 6:
  panelHeading(s,'Move the endpoint',64,208,530);panelHeading(s,'Bend the path',686,208,530);
  pairCurves(s,100,292,420,145,false);pairCurves(s,720,292,420,145,true);
  tx(s,'Endpoint explanation','End slightly to one side',64,455,530,55,23,C.teal);
  tx(s,'Bend explanation','Take a detour to the same endpoint',686,455,530,80,23,C.purple);
  const labels=['Desired path','GTDynamics','Robot commands'];
  labels.forEach((label,i)=>{tx(s,'Planner step '+i,label,64+i*405,564,340,48,25,C.ink,true,'center');if(i<2)arrow(s,420+i*405,575,37,C.muted);});
  tx(s,'Optimization detail','Joint limits and smoothness',469,625,340,34,18,C.muted,false,'center');
  break;
 case 7:
  panelHeading(s,'Predict success',64,214,530);panelHeading(s,'Predict improvement',686,214,530);
  tx(s,'Absolute question','Will this motion succeed?',64,291,530,100,28,C.blue,true);
  tx(s,'Relative question','Is it better than the\noriginal motion?',686,291,530,110,28,C.teal,true);
  tx(s,'Absolute explanation','Score the candidate on its own',64,447,510,90,23,C.muted);
  tx(s,'Relative explanation','Compare the candidate with\nwhat the policy would do',686,447,510,90,23,C.muted);
  tx(s,'Matched training','Both models use the same visual features and training examples.',64,615,1152,55,23,C.ink);
  break;
 case 8:
  await fig(s,'Fresh-state comparison',FIG+'/fresh64-relative-comparison.png',undefined,64,190,1152,354);
  tx(s,'Rescue count','14 failures rescued',64,589,540,55,30,C.teal,true);
  tx(s,'Loss count','20 successes lost',686,589,530,55,30,C.ink,true);
  tx(s,'Rollout count explanation','We ran each motion eight times from each starting state.',64,654,1120,34,18,C.muted);
  break;
 case 9:
  await fig(s,'Candidate set size comparison',FIG+'/candidate-set-size.png',undefined,64,185,1152,452);
  tx(s,'Diagnostic explanation','* Outcome-informed selection uses rollout results and is only a diagnostic.',64,660,1120,32,16,C.muted);
  break;
 case 10:
  tx(s,'Closing observation','A scorer can help on familiar motions,\nbut that gain can shrink on new shapes.',64,210,1152,120,32,C.ink,true);
  panelHeading(s,'Are better motions available?',64,401,530);
  panelHeading(s,'Can the scorer recognize them?',686,401,530);
  tx(s,'Opportunity meaning','Check what changing the motion\ncan actually achieve',64,466,530,94,23,C.muted);
  tx(s,'Ordering meaning','Check the ranking on the motions\nwe plan to search over',686,466,530,94,23,C.muted);
  tx(s,'Next experiment','Next: keep the motion set fixed and train the scorer on both motion shapes.',64,610,1152,76,24,C.teal);
  break;
 case 11:{
  const vals=[['Method','Success'],['Original policy','85.7%'],['Predict improvement','84.6%'],['Predict success','84.2%'],['Mulligan critic','83.4%'],['Foresight reconstruction','81.6%'],['FIERCE-inspired','83.8%'],['Uniform average','83.5%'],['Outcome-informed*','88.1%'],['Hindsight*','89.5%']];
  table(s,vals,130,187,1020,425,[760,260],18,4);
  tx(s,'Diagnostic explanation','* These use rollout outcomes. Hindsight also reuses the outcomes used for selection.',130,644,1020,54,17,C.muted);
  break;}
 case 12:
  table(s,[['Search method','Score queries','Success'],['Original policy','1','56.1%'],['Fixed grid','5','68.0%'],['Uniform search','37','70.1%'],['Adaptive CEM','37','70.3%']],96,209,1088,310,[580,250,258],23);
  tx(s,'Equal budget comparison','Adaptive search showed no clear advantage at the same budget.',96,565,1088,85,26,C.ink,true);
  tx(s,'Scalar scope','This test changed one correction parameter on 64 starting states.',96,658,1088,32,18,C.muted);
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
