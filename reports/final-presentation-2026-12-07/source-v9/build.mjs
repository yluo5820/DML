import { drawEarlyResults } from './early-results.mjs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { Presentation, PresentationFile } from '@oai/artifact-tool';
import { fileURLToPath } from 'node:url';
const AUTHOR_DIR=path.dirname(fileURLToPath(import.meta.url));
const ROOT=process.env.DML_SOURCE_ROOT || path.resolve(AUTHOR_DIR,'../../..');
const DIR=process.env.DML_BUILD_DIR || path.join(ROOT,'runs/final-presentation-revised-rebuild');
const SKILL=process.env.PRESENTATION_SKILL_ROOT;
if(!SKILL) throw new Error('Set PRESENTATION_SKILL_ROOT to the Codex presentations skill directory');
const { defineLayoutSlot, fillLayoutSlot, addSlideNumber } = await import(path.join(SKILL,'container_tools/native_layout_slots.mjs'));
const { makeNativeBulletParagraphs, resolvePresentationFont } = await import(path.join(SKILL,'container_tools/artifact_tool_utils.mjs'));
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
function notes(s,e){s.speakerNotes.text=e.cues.flatMap((text,index)=>index?[{runs:[]},{runs:[{run:text}]}]:[{runs:[{run:text}]}]);}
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
function block(s, label, copy, x, y, w, h, bodySize=19) {
 tx(s,label+' heading',label,x,y,w,39,22,C.ink,true);
 tx(s,label+' body',copy,x,y+46,w,h-46,bodySize);
}
function divider(s,y){line(s,'Section divider',64,y,1152,0,C.grid,1.5);}
function pairNote(s,label,text,x,y,w,h){
 tx(s,label+' heading',label,x,y,w,34,19,C.teal,true);
 tx(s,label+' body',text,x,y+39,w,h-39,17,C.ink);
}
function branchDiagram(s){
 const mid=318, join=298;
 tx(s,'Policy stage','Run the original policy',64,169,300,44,19,C.ink,true);
 tx(s,'Ranking stage','Score the next action',370,169,345,44,19,C.ink,true);
 tx(s,'Outcome stage','Resume the same policy',755,169,457,44,19,C.ink,true);
 tx(s,'Policy stage detail','Save the state and controller history',64,215,282,82,16,C.muted);
 tx(s,'Ranking stage detail','Choose before observing outcomes',370,215,347,70,16,C.muted);
 tx(s,'Outcome stage detail','Roll out every branch to success or the deadline',755,215,459,70,16,C.muted);
 curve(s,'Original policy rollout',68,288,join-68,52,C.nominal,[{moveTo:{x:0,y:30}},{cubicBezTo:{x1:72,y1:-3,x2:154,y2:46,x:join-68,y:30}}],4);
 const ys=[272,318,364], colors=[C.nominal,C.teal,C.purple], labels=['Original chunk','Alternative A','Alternative B'];
 for(let i=0;i<3;i++){
  const y=ys[i],top=Math.min(mid,y),bh=Math.max(1,Math.abs(mid-y));
  curve(s,'Branch '+i,join,top,72,bh,colors[i],[{moveTo:{x:0,y:mid-top}},{cubicBezTo:{x1:25,y1:mid-top,x2:47,y2:y-top,x:72,y:y-top}}],2.5);
  tx(s,labels[i],labels[i],374,y-15,221,32,16,colors[i],true);
  line(s,'Chosen sequence '+i,580,y,145,0,colors[i],4);
  arrow(s,725,y-8,28,C.muted);
  curve(s,'Matched continuation '+i,755,y-11,243,24,C.muted,[{moveTo:{x:0,y:11}},{cubicBezTo:{x1:78,y1:0,x2:144,y2:24,x:243,y:11}}],2.5);
  tx(s,'Outcome '+i,'Success / failure',1010,y-15,194,32,16,C.ink);
 }
 dot(s,'Shared simulator state',join,mid,6.5,C.ink);
}
for (const e of slides) {
 let s;
 if(e.number===1){
  s=p.slides.add();s.background.fill=C.white;
  tx(s,'Course','CS 8803  ·  DML final project',65,85,1100,37,19,C.muted);
  tx(s,'Title',e.title.replace('for robot','for\nrobot'),62,205,1160,152,43,C.ink,true);
  tx(s,'Subtitle',e.subtitle,65,395,1120,100,25,C.ink);
  tx(s,'Authors','Derek Huang and Yiran Luo',65,566,1130,40,20,C.ink);
  tx(s,'Date','December 7, 2026',65,623,1130,36,17,C.muted);
  notes(s,e);continue;
 }
 s=page(e);
 switch(e.number){
 case 2:
  block(s,'What an alarm can tell us','Detectors learn from episodes that end in success or failure. Some flag unfamiliar observations. Others track task progress or predict what the robot will see next. Each can give the robot an early warning.',64,175,1152,136,21);
  divider(s,325);
  block(s,'What a controller needs to decide','Suppose the fingers start closing while a can is still off-center. Should the robot keep reaching, shift sideways, or try another grasp? An alarm identifies a risky grasp. Choosing a correction requires knowing which of those actions gives the robot a better chance of finishing.',64,350,1152,163,21);
  divider(s,540);
  tx(s,'Research motivation','We tested how well the same score could warn of failure and guide the robot’s next action.',64,571,1135,87,22,C.teal,true);
  break;
 case 3: {
  const rows=[
   ['Paper','How the paper uses its score','What we evaluated'],
   ['Diff-DAgger','Uses diffusion denoising loss to decide when to ask an expert for help.','Denoising loss for each candidate in can pick-and-place.'],
   ['FAIL-Detect','Learns from successful demonstrations and flags unfamiliar behavior.','Two novelty scores for pick-and-place, RND and logpZO.'],
   ['Mulligan','Revisits failures for data collection. Its controller ranks action proposals by learned value.','Released actor and critic for square-nut assembly, with 32 proposals per decision.'],
   ['Foresight','Predicts future visual features under a proposed action and uses them to estimate failure risk.','Our reconstruction of the visual failure scorer for assembly.'],
   ['FIERCE','Uses progress and predicted failure to train a specialist policy.','A FIERCE-inspired progress and risk scorer for assembly.']
  ];
  const t=table(s,rows,64,168,1152,399,[192,505,455],17,8);
  const heights=[40,66,66,83,78,66];
  heights.forEach((height,i)=>{t.rows[i].height=height;if(i>0)t.getCell(i,0).text.bold=true;});
  tx(s,'Project controls','In pick-and-place, four additional networks let us vary access to the state, proposed action and history. In both tasks, the reference is the action the original policy would execute.',64,591,1152,82,18,C.ink);
  break;
 }
 case 4:
  block(s,'Predict failure','Before the robot acts, score its original action. Across episodes, how often does the detector give a higher risk score to a rollout that eventually fails? We measure this with AUROC.',64,173,1152,123);
  divider(s,306);
  block(s,'Rank alternatives and choose an action','At the same state, score several short action sequences. Does the detector rank successful alternatives above unsuccessful ones? Does executing its first choice improve task success over keeping the policy’s action?',64,325,1152,145);
  divider(s,492);
  block(s,'Explain when the ranking transfers','We vary the information given to the scorer, how its training examples are collected, and which actions it can choose. Testing an unfamiliar action family asks whether a useful ranking survives a change in the search space.',64,513,1152,157);
  break;
 case 5:
  branchDiagram(s);
  divider(s,389);
  await fig(s,'can-replay-poster',path.resolve(AUTHOR_DIR,'../media/can-poster.png'),undefined,64,401,512,288);
  tx(s,'Can replay caption','Can replay · Outcome-selected example',600,416,617,40,19,C.teal,true);
  tx(s,'Can intervention','Both branches start from the same saved state. On the right, the gripper moves 1 cm sideways during the first 0.4 seconds. The same policy continues in both branches.',600,462,612,125,18);
  tx(s,'Square-nut assembly comparison','In square-nut assembly, we apply the same test at step 60 with a six-command (0.3 s) intervention.',600,595,612,79,16,C.muted);
  break;
 case 6:
  drawEarlyResults(s,{tx,table,C});
  break;
 case 7:
  block(s,'When should we intervene?','In square-nut assembly, we compared step 36 with step 60 on the same 128 episodes. We picked a candidate using four rollout outcomes and tested it on four others, then swapped halves.',64,172,550,224,19);
  block(s,'Where should we spend training data?','On Can, we gave the same network a budget of 24,000 simulator steps per fit. One version saw one action in more states. Another saw three actions in fewer states. Both learned to predict task success.',665,172,550,224,19);
  tx(s,'Timing results','+0.39 vs. +0.78 points',64,420,547,47,25,C.blue,true);
  tx(s,'Timing interpretation','Gain over the native choice was small at both times. Intervening earlier gave no clear advantage in these trials.',64,479,543,145,19);
  tx(s,'Acquisition comparison','Three actions per training state minus one',665,404,550,39,19,C.ink,true);
  tx(s,'Acquisition results','−3.1 pp [−9.4, +3.1]',665,450,550,45,25,C.teal,true);
  tx(s,'Acquisition interval','95% paired interval',665,501,550,31,16,C.muted);
  tx(s,'Acquisition interpretation','Three actions yielded 34 successes in 64 test episodes. One action yielded 36. The original policy succeeded in 38.',665,551,550,117,18);
  break;
 case 8:
  await fig(s,'Can results with absolute and object-centered coordinates',FIG+'/h3-motion-transfer.png',undefined,64,160,1152,303);
  pairNote(s,'Transfer of the geometry advantage','Both scorers learned from the same branch outcomes. One used world coordinates, the other measured positions relative to the can. On familiar pulses, the object-centered scorer led by 6.45 points.',64,478,551,195);
  tx(s,'Transfer comparison','Decline in that advantage on held-out bends',663,478,551,38,18,C.teal,true);
  tx(s,'Transfer result','8.20 pp [2.34, 14.26]',663,518,551,45,25,C.ink,true);
  tx(s,'Transfer interval','95% paired interval for the decline',663,566,551,31,16,C.muted);
  tx(s,'Bend-only interpretation','The bend-only comparison was inconclusive (−1.76 pp [−6.05, +2.34]).',663,607,551,62,17);
  break;
 case 9:
  await fig(s,'Observed variation across 32 policy proposals',FIG+'/actor-bank-diagnostic.png',undefined,64,157,1152,326);
  pairNote(s,'Three ways to score the same proposals','Mulligan uses its released critic. Our Foresight reconstruction predicts future visual features and reads out failure risk. The FIERCE-inspired model adds progress supervision.',64,495,551,176);
  pairNote(s,'How much could selection change?','Only 27 of 128 episodes showed differences in observed success across proposals. Selecting with outcomes from separate rollouts improved on the native critic by 0.88 points on average.',665,495,551,176);
  break;
 case 10:
  tx(s,'Endpoint family','Shift the endpoint',66,163,542,40,22,C.ink,true);
  tx(s,'Bend family','Bend the approach',665,163,547,40,22,C.ink,true);
  pairCurves(s,86,224,430,78,false);pairCurves(s,688,224,426,78,true);
  tx(s,'Endpoint explanation','The wrist target moves sideways over six commands.',66,301,543,66,17);
  tx(s,'Bend explanation','The wrist deviates midway and returns to its planned endpoint.',665,301,546,66,17);
  divider(s,376);
  pairNote(s,'Generate executable alternatives','We start from the policy’s path. GTDynamics fits a joint trajectory for each edit, then we convert it to controller commands. Rotation and grip stay fixed. The bank has eight shifts, eight bends and two controls.',64,403,551,228);
  pairNote(s,'Train a scorer to estimate the gain','On the same 40 development states, one model learns each candidate’s success rate. A second learns its paired gain over the original action and switches only for a positive prediction. Both use the same visual feature extractor.',665,403,551,228);
  break;
 case 11:
  await fig(s,'Fresh comparison of refinement scorers with the original policy',FIG+'/fresh64-relative-comparison.png',undefined,64,160,1152,306);
  pairNote(s,'What prompted the follow-up','In the first 32 episodes, a selector using separate rollout outcomes reached 78.9%, versus 69.1% for the original policy. Foresight reached 70.7%. The largest gain required information unavailable when the robot acts.',64,486,552,191);
  tx(s,'Fresh relative comparison','Relative scorer minus original policy',665,486,551,36,19,C.teal,true);
  tx(s,'Fresh relative result','−1.17 pp [−6.45, +3.52]',665,526,551,44,24,C.ink,true);
  tx(s,'Fresh relative interval','95% paired interval',665,571,551,30,16,C.muted);
  tx(s,'Fresh paired outcomes','It switched at 53 of 64 states. Across 512 matched trials, it rescued 14 failures and lost 20 successes.',665,608,551,70,17);
  break;
 case 12:
  await fig(s,'Effect of increasing the number of available refinements',FIG+'/candidate-set-size.png',undefined,64,158,1152,318);
  pairNote(s,'Candidate coverage','On the same 64 assembly states, none of the three original learned selectors showed a clear gain from expanding the bank from six to 18 slots. The outcome-informed reference gained 0.63 points.',64,493,550,187);
  pairNote(s,'Limits of the comparison','Repeated rollouts share the same starting state. The 64 states determine uncertainty. Choosing with a few held-out outcomes measures a limited opportunity. Other policy checkpoints, intervention times or search spaces could yield different results.',665,493,551,187);
  break;
 case 13:
  block(s,'What the project establishes','Failure prediction and action selection answer different questions. A state-only alarm can identify difficult episodes while tying every candidate. A scorer that could rank sideways corrections in pick-and-place lost its advantage on a different action shape.',64,166,1152,153,20);
  divider(s,338);
  block(s,'What remains unresolved','A weak selection result can come from similar candidates, unreliable scoring, or both. The assembly experiments found little observed variation in most policy proposals. Structured refinements exposed some alternatives that worked, but the learned selectors struggled to identify them consistently.',64,358,1152,157,19);
  divider(s,529);
  tx(s,'Next controlled test','Next test',64,548,173,44,21,C.teal,true);
  tx(s,'Coverage intervention','Train one scorer on pulses alone and one on pulses and bends, with equal label budgets. Compare both on the same fresh states and actions. That tests whether training coverage explains the loss on bends.',239,548,970,108,19);
  break;
 case 14:
  table(s,[['Method','Task success'],['Original policy','85.7%'],['Predict gain over the policy','84.6%'],['Predict task success','84.2%'],['Mulligan critic','83.4%'],['Foresight reconstruction','81.6%'],['FIERCE-inspired','83.8%'],['Uniform random choice (expected)','83.5%'],['Select using separate rollouts','88.1%'],['Select in hindsight','89.5%']],84,173,1112,384,[807,305],17,4);
  tx(s,'Rollout reference explanation','The last two rows use simulator outcomes to choose. The first uses separate trials to choose and evaluate. Hindsight reuses the evaluation trials and gives an optimistic reference.',84,584,1108,86,18);
  break;
 case 15:
  table(s,[['Search method','Score calls','Task success'],['Original policy','1','56.1%'],['Fixed grid','5','68.0%'],['Evenly spaced grid','37','70.1%'],['Cross-entropy method (CEM)','37','70.3%']],76,180,1128,264,[590,260,278],20);
  block(s,'Why match the number of score calls?','The search varies one sideways correction on 64 Can episodes. Both dense searches found useful actions. CEM led the equally spaced grid by 0.2 percentage points. This experiment supports searching over lateral offsets, while the value of adapting the search remains uncertain.',76,476,1125,188,19);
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
console.log(JSON.stringify({pptx:DIR+'/.private/candidate.pptx',slides:p.slides.items.length,font}));
