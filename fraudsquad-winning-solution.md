# IEEE-CIS Fraud Detection 冠军方案解析

FraudSquad 由 Chris Deotte 和 Konstantin Yakovlev 组成。团队先根据匿名字段把可能属于同一张卡的交易归到一起，再把交易组的行为统计交给 CatBoost、LightGBM 和 XGBoost。模型各自打分后，团队还用更精细的卡组对预测做平滑。最终成绩是 Public ROC-AUC **0.9677**、Private ROC-AUC **0.9459**，位列第一。 [Kaggle 冠军方案 Part 1][part1] · [Part 2][part2] · [Chris 参与撰写的赛后技术复盘][nvidia]

## 1. 为什么先识别同一张卡

竞赛要求为每笔电商交易输出 `isFraud` 的风险分数，使用 ROC-AUC 衡量欺诈交易能否排在正常交易前面。交易表和身份表以 `TransactionID` 关联，但公开字段里没有可直接使用的客户 ID。发起方的标签说明指出，出现报告的拒付后，后续能够通过账户、邮箱或账单地址直接关联的交易也可能标为欺诈。因此，同一张卡或同一关联账户的交易通常有较强的标签一致性，交易之间的关联本身就是信号。 [Kaggle 竞赛数据][data] · [Part 1][part1] · [Kaggle 官方写作指南中的冠军案例][example]

训练集与测试集按时间分开，中间有间隔。冠军团队用重建的 UID 回看私榜，估计约 **68.2% 的交易行**属于训练中未见的客户，约 **16.4%** 属于已见客户，其余 **15.4%** 无法确定归属。一个模型即使很擅长认出旧客户，也得学会给大量新客户排序。 [Part 1][part1] · [Kaggle 官方写作指南中的冠军案例][example]

## 2. 用时间差重建客户代理键

Chris 的公开 XGBoost 分支把 `D1` 理解成与卡或客户起始事件有关的相对天数。对于同一主体，交易发生得晚了几天，这个计时值也往往增长几天。用交易日减去 `D1`，就得到一个较稳定的起始日信号。再和 `card1`、`addr1` 组合，可把共享卡属性和账单地址编码的交易进一步分组。 [Part 1][part1] · [How to Find UIDs][uid]

```text
交易日 = floor(TransactionDT / 86400)
D1n   = 交易日 - D1
UID   = (card1, addr1, D1n)
```

以下数值仅用于演示。前两笔交易的 `D1` 相差 4 天，交易日也相差 4 天，因此它们落入同一组。第三笔虽然有相同的卡字段和地址字段，推算出的起始日不同，会分到另一组。

| 交易日 | `D1` | `card1` | `addr1` | `D1n` | UID |
| ---: | ---: | ---: | ---: | ---: | --- |
| 20 | 12 | 1234 | 204 | 8 | `(1234, 204, 8)` |
| 24 | 16 | 1234 | 204 | 8 | `(1234, 204, 8)` |
| 24 | 5 | 1234 | 204 | 19 | `(1234, 204, 19)` |

这样的 UID 是代理键。不同卡可能撞到同一个组合，字段缺失或变化也可能拆散同一张卡的交易。团队先用对抗验证寻找候选字段，把样本是否来自测试集当作临时标签，再看哪些字段帮助区分训练和测试。变换后的 `D` 列和部分 `V` 列在作者的实验中提供了线索。对抗 AUC 高只能说明两批数据容易区分，候选字段能否帮助识别主体，还要看同组值的一致性和后续验证的效果。 [Part 2][part2] · [How to Find UIDs][uid]

## 3. 把 UID 变成新客户也有的特征

在 Chris 的 XGBoost 分支里，UID 用来分组，送入模型的是组统计。一个训练时未出现的 UID 也可以有交易笔数、金额波动和邮箱域名种类，模型因此能把学到的行为模式应用到新卡。 [Part 1][part1] · [Chris 的公开 XGBoost 笔记本][xgb] · [技术复盘][nvidia]

| 公开方案中的特征 | 给模型的信息 |
| --- | --- |
| UID 内的交易笔数、`TransactionAmt` 均值和标准差 | 交易活跃度、常见金额和金额波动 |
| UID 内的 `D4n`、`D10n`、`D15n` 均值和标准差 | 对齐后的时间锚点是否稳定，辅助判断一个组是否混入多个主体 |
| UID 内 `C` 系列计数和 `M` 系列匹配标记的均值 | 组内常见的计数水平和匹配模式 |
| UID 内邮箱域名、`C13` 和代表性 `V` 列的不同取值数 | 组内字段的一致性与行为多样性 |
| `card1`、`card1 + addr1` 等较粗粒度分组的频次或金额统计 | 精细 UID 交易太少时，可用更大的交易组提供参照 |

以金额特征为例，假设同一组的三笔交易金额为 20、22、78。组均值是 40，金额为 78 的那笔还保留自己的原始金额。树模型可以同时利用当前金额和组内行为，学到这笔交易在该组里的相对位置。公开代码还使用金额小数部分、类别组合和频次。团队也按缺失模式对匿名 `V` 列分块，结合块内相关性筛掉重复信息，再用验证成绩决定保留哪些特征。 [Part 2][part2] · [How to Find UIDs][uid] · [技术复盘][nvidia]

Chris 报告，加入这组 UID 聚合前后，XGBoost 的 Public AUC 从 **0.9510** 升到 **0.9602**，本地验证约提高 **0.01**。这组数字对应公开的 XGBoost 特征实验。团队还使用 Konstantin 的更精细 UID 脚本来分析客户归属和做预测后处理。 [How to Find UIDs][uid] · [Konstantin 的 UID 检测笔记本][precise]

## 4. 时间验证与按月分折分别解决什么问题

| 验证或训练方式 | 用途 |
| --- | --- |
| 训练 4 个月，跳过 1 个月，验证 1 个月 | 让特征选择面对更晚的交易，并模拟训练和测试之间的时间间隔 |
| 训练 2 个月，跳过 2 个月，验证 2 个月 | 检查同一批特征换一组窗口后是否仍有收益 |
| 按 UID 检查已见、未见和归属不确定的交易 | 看总 AUC 的变化来自哪个客户群，尤其关注新客户 |
| 以月份为组做 6 折 `GroupKFold` | 按整月留出产生折间模型和测试预测。某些折会用较晚月份训练、验证较早月份 |

Chris 也用按时间排序的前 75% 交易训练、后 25% 验证。当向前留出与按月分折给出的特征结论不一致时，他更信任向前留出。团队还用单列或一小组特征做跨月测试，把只在早期有效的列列为待删候选，再用完整模型确认删掉它们是否改善 AUC。 [Part 2][part2] · [Konstantin 的赛后摘要][summary] · [Part 2 阅读记录][reading]

## 5. 先融合模型，再对卡组平滑

Konstantin 负责 CatBoost 和 LightGBM，Chris 负责最终使用的 XGBoost，两人独立做特征。Konstantin 的验证总结显示，XGBoost 在已见客户上更强，LightGBM 在未见客户上更强，CatBoost 整体表现稳健。模型的差异让集成能覆盖不同客户群。 [Part 2][part2] · [Konstantin 的赛后摘要][summary]

1. **按交易融合模型。** 对一笔交易，可以对三个模型的分数等权平均。另一份最终提交采用堆叠，让二层 LightGBM 利用 CatBoost 和 XGBoost 的预测。公开复盘给出了融合结构。 [Kaggle 官方写作指南中的冠军案例][example]
2. **按精细 UID 平滑分数。** 同组测试交易共享组均值。Chris 在 UID 专帖中描述的版本还把同组可匹配的训练交易 `isFraud` 纳入均值。例如一个没有已知训练标签的卡组包含三笔测试交易，分数为 0.20、0.35 和 0.95，平滑后分别为 0.50。这个方法利用同组标签的相关性，错把不同卡合到一组时也会把风险传播给无关交易。 [How to Find UIDs][uid] · [技术复盘][nvidia]

| 方案 | Public AUC | Private AUC |
| --- | ---: | ---: |
| CatBoost 单模型 | 0.963915 | 0.940826 |
| LightGBM 单模型 | 0.961748 | 0.938359 |
| XGBoost 单模型 | 0.960205 | 0.932369 |
| 三模型等权融合，Konstantin 摘要中的基准 | 0.966889 | 0.944795 |
| 第一名最终提交 | **0.9677** | **0.9459** |

单模型与等权基准来自 Konstantin 的赛后摘要，冠军提交分数来自 Chris 参与撰写的技术复盘。等权基准和冠军提交是不同方案，两行分差包含融合方案的差异。对后处理本身，Chris 报告了 XGBoost 的同模型对照，Public AUC 从 0.9602 到 0.9618，Private AUC 从 0.9324 到 0.9341。 [Konstantin 的赛后摘要][summary] · [技术复盘][nvidia] · [How to Find UIDs][uid]

## 6. 竞赛批量预测和实时风控的区别

竞赛预测时可以一次处理整份无标签测试表，所以同组统计和后处理可以利用同批交易的特征或模型分数。实时风控只拥有当前及此前可用的数据，卡组金额统计需要按交易发生时能查到的历史来算，欺诈标签还受拒付确认时点影响。前向验证也应遵循同样的数据可用时间，否则离线 AUC 会低估上线时遇到的难度。 [Chris 的公开 XGBoost 笔记本][xgb] · [How to Find UIDs][uid]

## 来源与版本记录

本文保留用户提供的 [冠军复盘 Part 1][part1] 和 [Part 2][part2]。本次未能完整读取两篇页面正文。具体机制和分数交叉核对了 [Kaggle 官方改编案例][example]、[Konstantin 的赛后摘要][summary]、[Chris 的 UID 专帖][uid] 以及 [Chris 参与撰写的技术复盘][nvidia]。时间窗口和特征筛选细节还参考了 [Part 2 阅读记录][reading]。

- **2026-11-29** 新增中文冠军复盘，按章节记录 UID 构造、特征工程、验证、融合、后处理和成绩的出处，并在仓库 `README.md` 增加入口。

[part1]: https://www.kaggle.com/competitions/ieee-fraud-detection/discussion/111284
[part2]: https://www.kaggle.com/competitions/ieee-fraud-detection/writeups/fraudsquad-1st-place-solution-part-2
[data]: https://www.kaggle.com/competitions/ieee-fraud-detection/data
[example]: https://www.kaggle.com/solution-write-up-documentation
[summary]: https://www.kaggle.com/c/ieee-fraud-detection/discussion/111257
[uid]: https://www.kaggle.com/c/ieee-fraud-detection/discussion/111510
[xgb]: https://www.kaggle.com/code/cdeotte/xgb-fraud-with-magic-0-9600
[precise]: https://www.kaggle.com/code/kyakovlev/ieee-uid-detection-v6
[nvidia]: https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution/
[reading]: https://eda-ai-lab.tistory.com/448
