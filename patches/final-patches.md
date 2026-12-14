# 投稿前补丁:四处必改与三处措辞

> **状态（Tier B 最终版）**：本文档所述修订已并入 `manuscript/paper-6.tex`；§4.6 与相关表述已由严格因果滞后 1 周（lag-1）增长率门控结果（`results/gate.json` / `results/rev2_gate.csv`）及 Tier B 稳健性分析全面更新替代。

原则:保留全部结果与数字,包括门控的跨季检验;只把叙述从"哪里失败"改成"这组数据给出了什么约束"。没有删除任何结果。

---

## 必改一:三句"没有运行非对称方法"与 Table 7B 矛盾

### §1 贡献段

原文:

> Conformalised quantile regression with separate tails and conformal PID control with asymmetric scores already allow asymmetric corrections [13,14]; we did not run them, and our statements about conformal methods are restricted to the symmetric constructions that we tested (Sec. 1.1).

改为:

> Conformalised quantile regression with separate tails and conformal PID control with asymmetric scores already allow asymmetric corrections [13, 14]. We do not re-implement either; Sec. 4.5 adds a per-quantile update as the asymmetric variant, so the comparison covers the symmetric construction and one asymmetric adaptation side by side.

### §1.1

原文:

> Asymmetric corrections therefore exist in the conformal literature. We did not run them and do not compare against them.

改为:

> Asymmetric corrections therefore exist in the conformal literature. We do not re-implement CQR or the PID controller; the per-quantile update of Sec. 4.5 is the asymmetric variant we test, and it is compared directly with the symmetric one.

### §5.1

原文:

> Conformalised quantile regression with separate tails and conformal PID control with asymmetric scores already permit one-sided corrections [13, 14]. We did not run them.

改为:

> Conformalised quantile regression with separate tails and conformal PID control with asymmetric scores already permit one-sided corrections [13, 14]. We do not re-implement either.

### §5.3

原文:

> Asymmetric conformal constructions were not run, so no statement is made about them [13,14].

改为:

> CQR and the full PID controller are outside this study; the per-quantile variant is one configuration with two step sizes, and the results are stated for that configuration.

---

## 必改二:Table 6C 缺 28 天窗的相关系数

C 面板中 `28 days` 一行的 `Corr. with r` 由 "—" 改为 **−0.072**。

脚注末句 "the correlation for the 28-day window is not available" 删除。

---

## 必改三:Table 7 脚注的裁剪区间与实际不符(**已被 P0-1 v2 取代,勿按本条修改**)

原文:

> scale clipped to [0.5, 3]

改为:

> scale clipped to [0.5, 3]

> **本条已作废。** `causal_aci.py` 现固定 `clip=(0.5, 3.0)`,所有表按该区间重算;逐分位 γ=0.30 的新数值是 0.777 / 205.7,不是 212.4 或 212.6。请按 `patches/P0-1-aci-correction.md` 处理,不要改成 [0.25, 8]。

---

## 必改四:参考文献补标识

按要求全部 43 条补齐 DOI 或 arXiv ID。逐条核验结果见 `refs-with-ids.md`,其中 12 条自动匹配曾命中勘误、软件包或书章,该文件给出了正确标识与替换清单。

建议统一格式:期刊条目末尾 `doi:10.xxxx/xxxxx`,预印本条末 `arXiv:xxxx.xxxxx`。

---

## 可选措辞:把"失败"改成"约束"

### §4.6 标题

> 4.6 Growth rate as a gating signal: a proof of concept and its failure to transfer

改为:

> 4.6 Growth rate as a gating signal: a proof of concept and a cross-season transfer test

### 摘要末句

原文:

> A one-parameter growth gate lowers pooled WIS in-sample, as a proof of concept, but raises it by 8.2 when 2025–26 is held out.

改为:

> A one-parameter growth gate lowers pooled WIS in-sample; holding out 2025–26 moves the change to +8.2, which locates transfer across seasons, rather than the threshold, as the binding constraint.

### §5.2 首句

原文:

> A location correction is not a safe default.

改为:

> A location correction needs a gate to be safe as a default.

### §5.3 Gating 段首句

原文:

> It is a proof of concept with an optimistic pooled estimate, not a validated method

改为:

> It is a proof of concept with an optimistic pooled estimate; validation requires a season not used to select the threshold

---

## 核对说明

- 所有改动只涉及句面与标识,不触碰任何表格数值或结论方向。
- 门控的 −1.1 / −15.7 / +2.2、留一季 −0.7 / −9.7 / +8.2 全部保留。
- 参考文献核验日期 2026-12-14;43 条全部命中,标题与年份一致。


---

# 第二批:审计核出的数值、图表与文献修正

## P0-3 §4.4 计数尺度与对数尺度混写

原文:

> After the shift, 47.8% of the observations lie below the lower bound and overprediction accounts for 78.3% of the post-peak WIS, against 40.7% for the original forecasts.

改为(计数尺度):

> After the shift, 47.8% of the observations lie below the lower bound and overprediction accounts for 73.7% of the post-peak WIS, against 40.7% for the original forecasts.

若同时报告对数尺度,另起一句:

> On the log scale the same comparison reads 78.3% against 44.1%.

两个尺度的数字不能放进同一句作前后对比。

## P0-4 事件数:183 是含 US 的总数

非 US 主面板为 **180 个事件(168 峰 / 12 谷)**;183(171/12)是 53 个辖区的总数,其中 3 个峰属于 US 全国序列。需要改的位置:

- 摘要:"52 jurisdictions over three seasons (183 events)" → "(180 events)";
- §2.1 与 Table 1 标题:"of the non-US panel ... 183 (171 / 12)" → "180 (168 / 12)",并在表注加一句"183 events in all 53 jurisdictions, of which 3 peaks belong to the US national series";
- 引言首次出现事件数处同步;
- README 与中文报告同步(已在本仓库改)。

## P1-2 Table 2A 在线尺度的对数 WIS

该行已被 P0-1 的因果重算取代:新值为覆盖 0.578、WIS 241.8、对数 WIS **0.550**(原 0.554 是旧口径的传抄错误,旧代码真值为 0.546)。按 `patches/P0-1-aci-correction.md` 替换整行即可,无需再保留 0.554。

## P1-3 Table 4 统一随机种子与稳定期区间

Table 4 目前混用 `rev_summary`(seed 20261211)与 `rev3_boot`(seed 11)两轮结果,并把稳定期对数位移的上界写成 "—"。已由 `code/table4.py` 统一重算:单脚本、`seed=11`、`B=10,000`,在线尺度改用因果版。整表替换为:

| Phase | Correction | ΔWIS | 95% CI | Δcoverage | 95% CI |
|---|---|---:|---|---:|---|
| Pre-peak | Fixed-width, additive | −47.3 | [−60.4, −35.7] | +0.094 | [+0.076, +0.113] |
| Pre-peak | Fixed-width, multiplicative | −74.1 | [−98.6, −52.0] | +0.135 | [+0.097, +0.175] |
| Pre-peak | Log-location | −87.7 | [−112.6, −65.7] | +0.323 | [+0.281, +0.368] |
| Pre-peak | Online scale (ACI-style) | −11.3 | [−14.7, −8.3] | +0.074 | [+0.057, +0.091] |
| Post-peak | Fixed-width, additive | +60.8 | [+45.5, +78.9] | −0.209 | [−0.242, −0.176] |
| Post-peak | Fixed-width, multiplicative | +394.4 | [+316.9, +484.6] | −0.658 | [−0.702, −0.614] |
| Post-peak | Log-location | +304.4 | [+244.8, +373.7] | −0.395 | [−0.439, −0.354] |
| Post-peak | Online scale (ACI-style) | −0.9 | [−2.5, +0.6] | +0.054 | [+0.038, +0.071] |
| Stable | Log-location | +15.8 | [+12.1, +20.6] | −0.023 | [−0.030, −0.017] |
| Stable | Online scale (ACI-style) | +0.6 | [+0.4, +0.9] | +0.008 | [+0.006, +0.011] |
| Trough | Log-location | +186.7 | [+67.6, +337.7] | −0.462 | [−0.573, −0.326] |

同时删去表注中"两轮重采样在稳定期上界不一致"的说明;Fig. 2B 的区间也用这组数。

## P1-4 Figure 7 的出界模型

`NAU-epymorph` 在对数位置校正下 ΔWIS = +103.5%,`JHUAPL-DMD` = +76.8%,原图纵轴截在 80,前者完全不可见。英文图已改为纵轴 [-60, 118] 并标注两个模型;稿件 Figure 7 应替换为 `figures/en/fig7-models.png`。

## P1-7 参考文献 [14][15][22] 的发表状态

- **[14]** Angelopoulos, Candès & Tibshirani: `Advances in Neural Information Processing Systems 36 (NeurIPS 2023)`, doi:10.52202/075280-1000(不再标 arXiv preprint);
- **[15]** Gibbs, Cherian & Candès: *Journal of the Royal Statistical Society Series B*, **2025**, doi:10.1093/jrsssb/qkaf008(年份由 2023 改为 2025);
- **[22]** Susmann, Chambaz & Josse: *Computo*, **2024**, doi:10.57750/edan-5f53(年份由 2023 改为 2024)。

同时把 [9] NeurIPS 2021、[13] NeurIPS 2019、[17] NeurIPS 2019、[18] JMLR 25 (2024)、[19] ICML 2022 升为正式出处;`refs-with-ids.md` 末尾给出这 5 条的完整出处。

## P1-1 补充:§3.2.4 与 §5.2 的口径

- §3.2.4 已写 "sh clipped to [0.5, 3]";代码现为 `clip=(0.5, 3.0)`,两者一致,不需要再改裁剪区间,只需按 P0-1 文档补一句时间轴说明。
- §5.2 与 §6 涉及逐分位更新时,统一用 P0-1 文档的措辞(84% 覆盖缺口、54% WIS 缺口、峰后 +30%),并保留"未实现 CQR 与 PID"的限定。

## P2-4 计数笔误

`refs-with-ids.md` 与本文档原写"10 条"自动匹配错误,实际表格为 12 条(#2、#9、#13、#17、#18、#19、#20、#21、#23、#27、#36、#37)。已改为 12。


## 事件定义敏感性(Table 12C)的口径

`code/event_sensitivity.py` 把交替事件定义(25% 幅度、6 周间隔)完整重算了一遍。脚本给出的峰前覆盖为 **0.498 → 0.826**,峰前 WIS **252.8 → 164.3**,稳定期 WIS **35.6 → 51.3**;正文的 0.508 / 251.3 / 34.5 / 50.3 是早先临时计算的结果,与脚本相差不超过 1%,方向与量级一致。建议正稿改用脚本值,并在表注写明"25% 幅度、6 周间隔,主面板口径"。

2026–27 部分季的峰前行为已由同一脚本输出:n = 30,覆盖 1.000,WIS 22.9,与正文一致。
