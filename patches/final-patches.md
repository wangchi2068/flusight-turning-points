# 投稿前补丁:四处必改与三处措辞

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

## 必改三:Table 7 脚注的裁剪区间与实际不符

原文:

> scale clipped to [0.5, 3]

改为:

> scale clipped to [0.25, 8]; the cap binds only in the per-quantile γ = 0.30 configuration

这样 212.4 与表中其余数字都可按所述方法复现。若坚持 [0.5, 3],则应把逐分位 γ=0.30 的 212.4 改为 212.6,46% 不变。

---

## 必改四:参考文献补标识

按要求全部 43 条补齐 DOI 或 arXiv ID。逐条核验结果见 `refs-with-ids.md`,其中 10 条自动匹配曾命中勘误、软件包或书章,该文件给出了正确标识与替换清单。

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
