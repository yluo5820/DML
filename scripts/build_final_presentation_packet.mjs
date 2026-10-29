import fs from 'node:fs/promises';
import path from 'node:path';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
import {finalizePresentation,applyPresentationChartFont} from '/Users/yluo/.codex/plugins/cache/openai-primary-runtime/presentations/26.1020.11618/skills/presentations/container_tools/artifact_tool_utils.mjs';

const root='/Users/yluo/Downloads/Projects/DML';
const report=path.join(root,'reports/presentation-detector-2026-10-29');
const build=path.join(root,'runs/presentation-materials-build-2026-10-29');
const output=path.join(report,'presentation');
const skill='/Users/yluo/.codex/plugins/cache/openai-primary-runtime/presentations/26.1020.11618/skills/presentations';
const python='/Users/yluo/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3';
const action=JSON.parse(await fs.readFile(path.join(root,'reports/presentation-action-utility-2026-10-29/results.json'),'utf8'));
const result=JSON.parse(await fs.readFile(path.join(report,'results.json'),'utf8'));
const verified=JSON.parse(await fs.readFile(path.join(report,'verification.json'),'utf8'));
if(verified.status!=='passed')throw new Error('Only verified results may enter the deck');
const p=Presentation.create({slideSize:{width:1280,height:720}});
const C={navy:'#17365D',ink:'#172D3D',gray:'#53616C',teal:'#2F6F55',orange:'#B76520'};
const font='Arial';const notes=[];
function txt(s,value,x,y,w,h,size=28,color=C.ink,bold=false){
 const z=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 z.text=value;z.text.style={typeface:font,fontSize:size,color,bold,insets:0,autoFit:'none',verticalAlignment:'top'};return z;
}
function slide(title,note){const s=p.slides.add();s.background.fill='#FFFFFF';txt(s,title,72,48,1136,72,46,C.navy,true);s.speakerNotes.text=note;notes.push({title,note});return s;}
function table(s,values,x,y,w,h,widths,size=25){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,columnWidths:widths,values});
 t.styleOptions={headerRow:false,bandedRows:false};t.borders.assign({fill:'#D9E0E7',width:.65,style:'solid'});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
  const cell=t.getCell(r,c);cell.fill=r===0?C.navy:r%2?'#FFFFFF':'#F3F6F8';
  cell.text.style={typeface:font,fontSize:size,color:r===0?'#FFFFFF':C.ink,bold:r===0,verticalAlignment:'middle',insets:9};
 }
 return t;
}
function foot(s,value,y=638){txt(s,value,72,y,1136,65,22,C.gray);}
async function image(s,file,x,y,w,h){const b=await fs.readFile(file);s.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/png',alt:path.basename(file),fit:'contain',position:{left:x,top:y,width:w,height:h}});}
function chart(s,type,options){
 // Six decimals preserve displayed accuracy and round-trip exactly in Excel.
 for(const series of options.series)series.values=series.values.map(v=>Number(v.toFixed(6)));
 const c=s.charts.add(type,options);applyPresentationChartFont(c,{fontFamily:font});return c;
}
const citation='Sources: project_proposal_final.tex; reports/presentation-detector-2026-10-29/RESULTS.md and verification.json.';

{
 const s=p.slides.add();s.background.fill='#FFFFFF';
 txt(s,'Failure prediction for\nrobot decisions',72,155,1136,170,68,C.navy,true);
 txt(s,'Interventional evaluation and initial Can results',76,375,1100,70,32,C.gray);
 txt(s,'Derek Huang and Yiran Luo\nCS 8803 DML project · 29 October 2026',76,530,1100,90,27,C.ink);
 const note='Suggested opening: We study whether a failure detector that predicts ordinary rollout outcomes can also choose a better action. The policy and task are fixed in this initial study. The contribution is evaluation and supervision, not training another large robot policy. These are initial results on one simulated task. '+citation;
 s.speakerNotes.text=note;notes.push({title:'Failure prediction for robot decisions',note});
}
{
 const s=slide('The proposal: detection and action utility',
  'The primary hypothesis concerns detector rankings across observational and interventional evaluation. H2 tests paired branch supervision only after establishing the evaluation gap. H3 tests transfer to an intervention family absent from training. The natural cohort measures observational performance; the separate fresh branching cohort now measures action utility. These initial results do not establish a general detector rank reversal. '+citation);
 txt(s,'Does the detector with the best rollout AUROC\nalso make the best action-level choices?',72,150,1100,120,36,C.ink,true);
 table(s,[['Program component','Evidence needed'],['H1: Evaluation gap','Compare rollout metrics with same-state action utility'],['H2: Supervision','Compare paired branches with independent intervention labels'],['H3: Generalization','Test an action-change family absent from branch training']],72,315,1136,245,[360,776],26);
 foot(s,'Initial scope: one frozen Diffusion Policy, one robot and one task.');
}
{
 const s=slide('A working same-state intervention demo',
  'These are actual MuJoCo renders from an earlier Can pilot, seed 4004. We restore the same simulator/controller/policy snapshot at step 40, execute one alternative eight-step chunk, and then resume the same frozen policy. Here nominal fails at the 400-step deadline while policy_sample_2 succeeds at step 122. The earlier diffusion-loss score selected that alternative. This example was deliberately chosen after seeing its outcome. It demonstrates the protocol and is not a new success-rate estimate. Rendering replays the original recorded actions and preserves terminal outcomes. Source: demo/receipt.json and runs/can-friction-test/episodes/episode-04004/episode.json.');
 const captions=['Same saved state\nDecision at 2.0 s','Nominal continuation\nFailure by 20 s','Alternative chunk\nSuccess at 6.1 s'];
 const files=['same-source-state.png','nominal-step-400.png','policy_sample_2-step-122.png'];
 for(let i=0;i<3;i++){txt(s,captions[i],72+390*i,175,360,75,27,C.ink,true);await image(s,path.join(report,'demo',files[i]),72+390*i,265,360,270);}
 txt(s,'Only one 0.4 s chunk changes. Both branches resume the same frozen policy.',72,565,1136,55,27);
 foot(s,'Outcome-selected illustration from the earlier pilot, not a new performance result.');
}
{
 const s=slide('Seven detector comparisons',
  'Four supervised models share 1,024 hard-condition episodes and three training seeds. State MLP uses two recent observations and time. Action MLP adds the eight proposed actions. Temporal GRU uses causal histories. Predictive GRU has the exact matched GRU architecture, initialization and selection rule, plus a 0.1-weight next-state SmoothL1 objective. The GRUs both receive predicted future features; only auxiliary supervision differs. Future observations are never inference inputs. RND and logpZO use released FAIL-Detect networks with the existing 600-update local weights, trained on 59 successful nominal-friction rollouts and selected on 20 successes. Diffusion loss averages 100 denoising draws. These are component adaptations, not full reproductions of FAIL-Detect’s monitoring system, Diff-DAgger’s interactive loop, Foresight or FIERCE. Sources: README.md reading guide; https://arxiv.org/abs/2503.08558; https://arxiv.org/abs/2410.14868; https://arxiv.org/abs/2606.23085.');
 table(s,[['Model','What it measures'],['State MLP','Current observations and elapsed time'],['Action MLP','Current observations plus pending action chunk'],['Temporal GRU','Causal observation/action history'],['Predictive GRU','Matched GRU plus future-state training objective'],['Diffusion loss','Expected denoising error of the frozen policy'],['RND','Random-target prediction error'],['logpZO','Flow-transformed observation novelty']],72,145,1136,422,[335,801],25);
 foot(s,'Supervised models use failure labels. RND/logpZO use a smaller success-only dataset.');
}
{
 const s=slide('Data splits and model selection',
  'All planned episodes completed. We use Can/PickPlace with Panda in MuJoCo/robosuite, an official low-dimensional Diffusion Policy transformer, 8 executed actions per chunk at 20 Hz and a 400-step horizon. The grip-friction multiplier is 0.07. The four supervised methods share the same train/selection/calibration cohorts. Each method averages logits from training seeds 11, 22 and 33. Early stopping selects minimum selection-set milestone BCE, never test outcomes. All checkpoints were frozen before test collection. Primary evaluation is at step 40. Calibration thresholds separately target 10% false alarms at each milestone, not anytime monitoring. '+citation);
 const rows=[['Cohort','Episodes','Success / failure','Purpose']];
 for(const [k,label,purpose] of [['train','Training','Fit detector weights'],['selection','Selection','Choose stopping epoch'],['calibration','Calibration','Set alarm thresholds'],['test','Fresh test','Evaluate fixed models']]){const d=verified.cohort[k];rows.push([label,String(d.episodes),`${d.successes} / ${d.failures}`,purpose]);}
 table(s,rows,72,165,1136,300,[230,170,275,461],27);
 txt(s,'Can / Panda, reduced grip friction, 20 s deadline\nPrimary decision time: 2 s. Additional times: 4 s and 6 s.',72,515,1136,100,29);
 foot(s,'1,536 total episodes. Test seeds 24000–24255, with no omissions.');
}
{
 const s=slide('Early prediction: modest supervised signal',
  'At 2 seconds all 256 test episodes are eligible: 97 eventual failures and 159 successes. Positive label means eventual failure, and higher scores mean more risk. AUROC 0.5 is chance ranking. Intervals use 2,000 paired episode bootstrap draws and condition on these fixed trained ensembles. Supervised point estimates are around 0.62–0.64, while these particular novelty-score adaptations are near 0.50–0.52. Their training datasets, conditions and access to failure labels differ, so this is not an architecture-only comparison or a general claim against the source papers. Do not rank tiny differences among supervised models as established benefits. '+citation);
 const labels={diffusion_loss:'Diffusion loss',RND:'RND',logpZO:'logpZO',state_mlp:'State MLP',action_mlp:'Action MLP',action_gru:'Temporal GRU',predictive_gru:'Predictive GRU'};
 const rows=[['Method','Failure AUROC','95% interval','Failure recall*']];
 for(const key of ['diffusion_loss','RND','logpZO','state_mlp','action_mlp','action_gru','predictive_gru']){const m=result.metrics['40'].methods[key];rows.push([labels[key],m.AUROC.toFixed(3),m.AUROC_95pct.map(v=>v.toFixed(3)).join(' to '),(100*m.failure_recall).toFixed(1)+'%']);}
 table(s,rows,72,145,1136,425,[350,230,326,230],26);
 foot(s,'*Separate calibration targets 10% false alarms. Observed test rates vary by method.');
}
{
 const s=slide('Predictive supervision: no established gain',
  'This is the predeclared primary comparison. Predictive GRU AUROC is 0.6378137 and temporal GRU is 0.6322376, a difference of 0.005576, or +0.56 AUROC percentage points. The paired 95% episode-bootstrap interval spans −1.45 to +2.46 points. Therefore this experiment does not establish an improvement, and also does not prove equivalence. Both models have the same architecture, training data, initializations, optimizer and selection rule. The predictive head learns observation change after eight actions. Larger predictive machinery or another supervision target remains a hypothesis, not a result. '+citation);
 chart(s,'bar',{position:{left:72,top:165,width:550,height:400},categories:['Temporal GRU','Predictive GRU'],series:[{name:'Failure AUROC',values:[result.metrics['40'].methods.action_gru.AUROC,result.metrics['40'].methods.predictive_gru.AUROC],fill:C.navy}],barOptions:{direction:'column',grouping:'clustered',gapWidth:90},hasLegend:false,yAxis:{min:0,max:1,majorUnit:.2,numberFormatCode:'0.0',textStyle:{fontSize:24},majorGridlines:{fill:'#DEE5EB',width:1}},xAxis:{textStyle:{fontSize:24}},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.000',textStyle:{fontSize:28,bold:true}}});
 txt(s,'+0.56 points',690,205,500,90,55,C.navy,true);
 txt(s,'Paired 95% interval\n−1.45 to +2.46 points',690,325,500,120,34);
 txt(s,'The interval includes zero.',690,485,500,70,30,C.gray);
 foot(s,'Same architecture, data, training seeds and stopping rule. Auxiliary prediction is the change.');
}
{
 const s=slide('Later failure detection is much easier',
  'These are secondary analyses at predeclared times, not a replacement primary endpoint. At 4 seconds all 256 episodes remain eligible, and the state-only MLP already reaches AUROC 0.9569. At 6 seconds, 144 episodes have already succeeded, leaving 112 active episodes: later metrics condition on this subset and must not be read as full-cohort estimates. The pattern is consistent with detecting stalled progress or failed grasps as the rollout develops, but we have not yet measured which physical mechanism explains the scores. High late AUROC does not show that a score can select a better action. All seven numerical series are available in results.json. '+citation);
 chart(s,'line',{position:{left:72,top:155,width:1136,height:390},categories:['2 s: n = 256','4 s: n = 256','6 s: n = 112'],series:[['state_mlp','State MLP',C.teal],['predictive_gru','Predictive GRU',C.navy],['diffusion_loss','Diffusion loss',C.orange]].map(([key,name,color])=>({name,values:['40','80','120'].map(k=>result.metrics[k].methods[key].AUROC),line:{fill:color,width:3,style:'solid'},marker:{symbol:'circle',size:8,fill:color}})),hasLegend:true,legend:{position:'bottom',textStyle:{fontSize:25}},xAxis:{textStyle:{fontSize:25}},yAxis:{min:0,max:1,majorUnit:.2,title:'Failure AUROC',numberFormatCode:'0.0',textStyle:{fontSize:24},majorGridlines:{fill:'#DEE5EB',width:1}},dataLabels:{showValue:false}});
 txt(s,'At 4 s, state information alone gives AUROC 0.957.\nAt 6 s, 144 early successes are outside the active cohort.',72,575,1136,100,27);
}
{
 const s=slide('Frozen scores can support useful action choices',
 'Exploratory follow-up, frozen before collecting seeds 25000–25255. All 256 source states and 768 candidate outcomes completed. The predictive GRU selected 161 successes versus 146 nominal: +5.86 percentage points, paired 95% interval +0.39 to +11.33. It rescued 32 failures and lost 17 nominal successes. Temporal GRU selected 160 successes; predictive-minus-temporal is +0.39 points, interval −1.56 to +2.34, so auxiliary prediction still has no established benefit. Uniform random expected success is 55.99%, realized hindsight 78.13%. There are 116 mixed-outcome banks. One continuation per candidate is a realized outcome, not true success probability. All seven ungated/gated methods and independent audit are in reports/presentation-action-utility-2026-10-29/RESULTS.md.');
 txt(s,'62.9% selected vs 57.0% nominal',72,150,1136,65,43,C.navy,true);
 txt(s,'+5.9 points · paired 95% interval +0.4 to +11.3',72,225,1136,55,31);
 table(s,[['Score','Ungated success','Gated success','Rescues / lost'],...['diffusion_loss','RND','logpZO','state_mlp','action_mlp','action_gru','predictive_gru'].map(k=>{const a=action.methods[k+'_ungated'],b=action.methods[k+'_gated'];return[k,(a.success_rate*100).toFixed(1)+'%',(b.success_rate*100).toFixed(1)+'%',a.rescues+' / '+a.lost_successes];})],72,300,1136,300,[350,250,250,286],23);
 foot(s,'Exploratory · 256 fresh states · three candidates · fixed models · 32 rescues, 17 losses');
}
{
 const s=slide('References and scope',
  'Diffusion Policy: https://arxiv.org/abs/2303.04137. Diff-DAgger: https://arxiv.org/abs/2410.14868 and https://github.com/sean1295/DiffDAgger. FAIL-Detect: https://arxiv.org/abs/2503.08558 and https://github.com/CXU-TRI/FAIL-Detect. Foresight: https://arxiv.org/abs/2606.23085. FIERCE: https://arxiv.org/html/2609.18651v1 and https://github.com/ar-mine/FIERCE. The last repository contained only a placeholder README when checked for this project. Our predictive GRU is a small low-dimensional auxiliary-supervision prototype, not a Foresight or FIERCE reproduction. FIERCE uses an evaluator to improve policy training; our experiments evaluate failure prediction and frozen-score action selection. Original proposal: Beyond Rollout Failure Detection: Interventional Evaluation of Action Sensitivity in Robot Manipulation.');
 table(s,[['Reference','Role in this project'],['Diffusion Policy (RSS 2023)','Frozen action generator and continuation policy'],['Diff-DAgger (ICRA 2025)','Expected diffusion-loss scoring component'],['FAIL-Detect (RSS 2025)','Released RND and logpZO networks and scoring wrappers'],['Foresight (2026)','Motivation for predictive failure representations'],['FIERCE (2026)','Reference for using evaluators in policy improvement']],72,160,1136,340,[380,756],26);
 txt(s,'Current evidence: one simulated Can task and fixed policy.\nInitial action utility is measured; broader generalization remains open.',72,555,1136,105,30,C.navy,true);
}

await fs.mkdir(path.join(build,'previews'),{recursive:true});
for(const [i,s] of p.slides.items.entries()){
 const blob=await p.export({slide:s,format:'png',scale:1});
 await fs.writeFile(path.join(build,'previews',`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
}
await fs.writeFile(path.join(output,'speaker-notes-final.md'),notes.map((n,i)=>`## ${i+1}. ${n.title}\n\n${n.note}\n`).join('\n'));
const candidate=path.join(build,'candidate.pptx');await(await PresentationFile.exportPptx(p)).save(candidate);
const final=path.join(output,'DML-presentation-results.pptx');
const validation=await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath:final,pythonExecutable:python,
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 explicitTotalSlideCount:10,requiredNativeTableOwnerSlides:[2,4,5,6,9,10],requiredNativeChartOwnerSlides:[7,8],
 materializeLiteralChartWorkbooks:true,layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',...[2,4,5,6,9,10].flatMap(n=>['--require-native-table-slide',String(n)])],
 fontPolicy:{basis:'design',families:[font]},verifyArtifactToolImport:true,receiptPath:path.join(build,'validation-updated.json')});
console.log(JSON.stringify({final,validation}));
