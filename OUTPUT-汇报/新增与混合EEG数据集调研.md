# 新增与混合 EEG 数据集调研

核对日期：2026-11-07。目标：为 LEADv2 四疾病研究寻找独立外部测试和多诊断、多采集范式测试数据。这里的“混合”区分为**同一批被试的多诊断**与**同一批被试的多范式**；把不同医院的数据直接合并并不能自动构成可靠的四分类数据集。

## 下载进度（2026-11-07）

| 数据集 | 本地状态 | 本地位置 |
|---|---|---|
| ASEEG | 已下载 EC、EO 与被试信息表；全部通过发布方 MD5 校验 | `FYP/downloaded_datasets/ASEEG/` |
| Racz 等 SZ | 已下载原始 EEG 压缩包及信息表；MD5 与 ZIP CRC 校验通过 | `FYP/downloaded_datasets/Racz_SZ/` |
| ds006036 | 已下载 NEMAR 的 OpenNeuro 镜像压缩包；ZIP CRC 校验通过；尚未解压和预处理 | `FYP/downloaded_datasets/ds006036/` |
| TDBRAIN | 未下载；须本人 ORCID 登录并接受数据使用协议 | [访问入口](https://www.brainclinics.com/resources/tdbrain-dataset) |
| MODMA | 未下载；须向维护方提交数据访问申请 | [申请入口](https://modma.lzu.edu.cn/data/application/) |

三套已下载的数据总计约 4.71 GB。`download_manifest.json` 保存每个文件的来源、大小及可用的 MD5。原始压缩包仅下载与校验，尚未接入模型或开始训练；数据目录已加入 `.gitignore`。

| 数据集 | 标签与范式 | 与现有数据的关系 | 建议用途与优先级 | 入口 |
|---|---|---|---|---|
| **ASEEG** | 精神分裂症 51 人、健康对照 50 人；19 通道；闭眼及睁眼静息态 | 独立于目前的 RepOD；共 101 人、198 份记录，部分范式记录可能缺失 | **优先 1**：先只用闭眼做 SZ 外部测试，再做睁眼/闭眼泛化。Zenodo 提供 EC.rar、EO.rar 和被试信息表，总计约 529 MB | [原始数据](https://zenodo.org/records/18029536) |
| **OpenNeuro ds006036** | AD 36、FTD 23、健康对照 29；睁眼及间歇光刺激；19 通道 | 与正在使用的 ds004504 **同一批 88 名被试** | **优先 2**：按被试 ID 配对，测试闭眼静息态训练→光刺激条件测试的范式迁移；绝不能把两套记录分别放入训练集和测试集后声称独立被试泛化 | [原始数据](https://openneuro.org/datasets/ds006036/versions/1.0.2)、[数据说明论文](https://www.mdpi.com/2306-5729/10/5/64) |
| **TDBRAIN** | 1,274 人；主要诊断包括 MDD 426、ADHD 271、主观记忆问题 SMC 119、OCD 75；静息态及听觉 Oddball、视觉 1-back | 同一实验室的多诊断、多范式资料；**不覆盖现有四种目标疾病的全部标签** | **优先 3**：先做 MDD/非 MDD，再研究任务与范式泛化；若将其他诊断纳入“非 MDD”，应与健康对照分开报告。下载须 ORCID 登录并接受数据使用协议 | [申请/下载](https://www.brainclinics.com/resources/tdbrain-dataset)、[数据说明论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC9198070/) |
| **MODMA 128 通道静息态** | MDD/健康对照；另有 ERP 和 3 通道版本 | 独立于 Mumtaz；通道与现有 19 通道数据不同 | **优先 4**：用于 MDD 外部测试。先确认能否从 128 通道找到一致的电极与参考方式；3 通道版不宜直接与 19 通道版比较。官网需提交访问申请 | [申请入口](https://modma.lzu.edu.cn/data/application/)、[数据说明论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC9018722/) |
| **Racz 等精神分裂症 EEG** | SZ 38、健康对照 39；64 通道、1000 Hz，闭眼静息态原始 EEG | 独立于 RepOD，也独立于 ASEEG | **优先 5**：第二个 SZ 外部测试来源；Zenodo 压缩包约 2.4 GB | [原始数据](https://zenodo.org/records/14808296) |

## 已有数据中的多范式机会

- [Mumtaz MDD 的 NEMAR 整理版](https://nemar.org/dataset/nm000114)包含闭眼静息、睁眼静息和听觉 Oddball P300。它是现有 **MDD-Mumtaz 的重新整理版本**，不能当作新的独立 MDD 测试集；可以提取尚未使用的睁眼和 P300 记录做同被试跨范式实验。
- [NEMAR on004504](https://nemar.org/dataset/on004504)是现有 OpenNeuro ds004504 的镜像，也不能计为新数据。

## 建议的测试顺序

1. **先检查标签和被试身份**：每个数据集建立 `dataset/source/subject_id/diagnosis/paradigm/channel_names/sampling_rate/reference` 元数据表；避免同一被试跨训练/测试，避免把数据来源当成疾病标签。
2. **ASEEG 闭眼外测**：复用现有 RepOD 的 SZ/HC 任务，统一实际共有电极、参考和频率范围；只用原训练集确定预处理和阈值，ASEEG 作为未见过的测试来源。然后再测 ASEEG 睁眼条件。
3. **ds006036 范式测试**：与 ds004504 按被试配对，先固定模型测试跨范式性能；统计指标以被试为单位。若重新训练，两种范式的同一被试必须进入同一折。
4. **TDBRAIN/MODMA MDD 外测**：先分别做 MDD/健康对照；在 TDBRAIN 中，其他疾病单列为未知或其他类。比较“同源测试”和“异源测试”的患者级性能。
5. **之后再做四疾病模型**：现阶段未核实到一套同时包含 AD、FTD、MDD、SZ 且同一采集体系的公开 EEG 队列。多个来源直接拼接做四分类会让数据集来源与标签高度绑定；应先用跨来源同病种验证、来源预测器、留一来源测试评估这种混杂，再决定四分类设计。

数据集人数、范式、下载条件依据上述原始数据仓库与原始数据说明论文；下载后仍需核查具体文件、诊断列、缺失记录和电极名称。
