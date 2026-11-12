import path from 'node:path';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url);
const PptxGenJS=require('pptxgenjs');
const pptx=new PptxGenJS();
pptx.layout='LAYOUT_WIDE';pptx.lang='zh-CN';pptx.author='Hua Chunyang';pptx.title='FYP汇报';
pptx.theme={headFontFace:'Microsoft YaHei',bodyFontFace:'Microsoft YaHei',lang:'zh-CN'};
const INK='222222',MUTED='5A5A5A',WHITE='FFFFFF',BORDER='B5B5B5';
function txt(s,v,x,y,w,h,size=21,bold=false,color=INK,align='left'){
 s.addText(v,{x,y,w,h,fontFace:'Microsoft YaHei',fontSize:size,bold,color,align,valign:'mid',margin:0,fit:'shrink',breakLine:false});
}
function slide(title){const s=pptx.addSlide();s.background={color:WHITE};txt(s,title,.58,.33,12.0,.67,31,true);return s}
function table(s,rows,x,y,w,colW,rowH,size=19){
 s.addTable(rows.map((r,i)=>r.map(v=>({text:String(v),options:{bold:i===0,margin:.11}}))),{x,y,w,colW,rowH,border:{type:'solid',color:BORDER,pt:.6},fill:WHITE,color:INK,fontFace:'Microsoft YaHei',fontSize:size,margin:.11,valign:'mid',autoFit:false});
}
let s=pptx.addSlide();s.background={color:WHITE};
txt(s,'基于 LEADv2 的多疾病 EEG 识别',1.08,2.05,11.17,.74,34,true,INK,'center');
txt(s,'文献引导的频段掩码训练与跨数据集验证',1.08,3.02,11.17,.63,23,false,MUTED,'center');

s=slide('1. 目前尝试的模型方法');
txt(s,'模型',.63,1.56,1.3,.43,21,true);txt(s,'基于 LEADv2，共用 EEG 编码器；AD、FTD、MDD、SZ 分别设置识别任务。',2.15,1.48,10.55,.62,20);
txt(s,'泛化实验',.63,2.72,1.5,.43,21,true);txt(s,'比较了均衡采样、来源对抗、一致性约束和条件建模。',2.15,2.65,10.55,.59,20);
txt(s,'目前效果',.63,3.85,1.5,.43,21,true);txt(s,'Racz-SZ 同源五折中，来源对抗的 AUROC 最高（0.813）。',2.15,3.75,10.55,.60,20);
txt(s,'另行进行的跨数据集外测仍接近随机水平。',2.15,4.27,10.55,.55,20);
txt(s,'目前这些还是已尝试的方法，不能认定为已验证有效的创新模块。',.63,5.98,12.0,.55,18,false,MUTED);

s=slide('2. 文献引导的频段掩码训练');
txt(s,'拟研究方案（尚未完全验证）',.63,1.16,12.0,.44,22,true);
txt(s,'根据已有研究设置各疾病的候选频段：',.63,1.85,12.0,.45,20);
txt(s,'AD：θ、α     FTD：α、θ     MDD：β、α、θ     SZ：静息态 6–9 Hz',.63,2.35,12.0,.55,20);
txt(s,'训练',.63,3.17,1.4,.43,21,true);txt(s,'按疾病设置掩码概率：候选频段较常保留，其余频段较常遮蔽；',2.10,3.09,10.58,.54,19);
txt(s,'约束完整输入和掩码输入的疾病预测保持一致。',2.10,3.59,10.58,.48,19);
txt(s,'验证',.63,4.42,1.4,.43,21,true);txt(s,'对比无掩码、随机掩码，并反向遮蔽候选频段检查性能变化。',2.10,4.35,10.58,.52,19);
txt(s,'先在 RepOD 与 Racz-SZ 做双向外测，再扩展到有独立来源的疾病任务。',2.10,4.84,10.58,.57,18);
txt(s,'论文中的频段关联只用来提出假设，不代表这些频段导致疾病。',.63,6.29,12.0,.46,16,false,MUTED);

s=slide('3. 公开数据集上的同源结果');
txt(s,'四个任务各做了 5 次被试划分。下表是验证集的平均被试准确率。',.63,1.44,12.0,.56,20);
table(s,[['任务','公开数据集','平均准确率','每次验证人数'],['AD / 健康对照','ADFTD-RS','85.7%','7'],['FTD / 健康对照','ADFTD-RS','84.0%','5'],['MDD / 健康对照','MDD-Mumtaz','86.7%','6'],['SZ / 健康对照','RepOD','90.0%','2']],.63,2.23,12.03,[3.52,3.26,2.76,2.49],[.68,.68,.68,.68,.68],19);
txt(s,'训练与验证来自同一数据集。SZ 每次仅验证 2 人，90% 的结果不够稳定。',.63,6.05,12.0,.56,18,false,MUTED);

s=slide('4. 目前最好方法的结果（SZ 同源测试）');
txt(s,'在已比较的四种泛化训练方案中，来源对抗的 Racz-SZ 同源五折 AUROC 最高。',.63,1.41,12.0,.68,20);
table(s,[['训练方法','Racz-SZ 平均 AUROC','Racz-SZ 平均平衡准确率'],['均衡采样','0.770','69.3%'],['来源对抗','0.813','69.5%'],['一致性约束','0.767','67.9%'],['条件建模','0.780','67.7%']],.63,2.25,12.03,[4.42,3.93,3.68],[.66,.66,.66,.66,.66],19);
txt(s,'“最好”仅指此数据集内部的 AUROC。来源对抗尚未在相同协议下完成独立外测。',.63,6.05,12.0,.58,18,false,MUTED);

s=slide('5. 换一个数据集后的结果');
txt(s,'RepOD 与 Racz-SZ 都包含精神分裂症患者和健康对照，但来自不同研究。',.63,1.43,12.0,.62,20);
table(s,[['训练 → 外部测试','测试人数','平均平衡准确率','平均 AUROC'],['RepOD → Racz-SZ','75','48.7%','0.503'],['Racz-SZ → RepOD','28','45.7%','0.506']],.63,2.47,12.03,[4.2,2.15,3.14,2.54],[.77,.77,.77],19);
txt(s,'两个方向的 AUROC 都约为 0.50，现有外测还不能证明模型可识别新来源的数据。',.63,5.39,12.0,.61,20);
txt(s,'本页外测与上一页的来源对抗同源测试是不同实验，不能直接当作改进前后比较。',.63,6.13,12.0,.55,17,false,MUTED);

await pptx.writeFile({fileName:path.join('C:/Users/ROG/Desktop/FYP','OUTPUT-汇报','FYP汇报_模板版_最佳方法结果_可编辑.pptx')});
