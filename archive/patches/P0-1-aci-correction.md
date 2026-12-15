# P0-1 修正(v2):因果时间轴与统一裁剪

> **状态（Tier B 最终版）**：本文档中的因果时间轴与 `[0.5, 3.0]` 裁剪修正已全部合入 `manuscript/paper-6.tex`；`paper-6.tex` 同时已进一步补充无锚定 `add_quant` 对照、`gate.py` 严格因果滞后 1 周增长率门控、`vintage_sensitivity.py` 实时版本/延迟验证及 `robustness_extra.py` 稳健性检验。

## 修正记录

v1 修了更新循环里的裁剪,却漏改 `run()` 的默认参数,调用处也未传参,因此除 γ=0.05 外,表里的数字实际来自 [0.25, 8],与文档宣称的 [0.5, 3] 不符。审计指出后已重修:

- `run()` 默认 `clip=(0.5, 3.0)`;裁剪只在这一处实现,`s_range()` 删除,由 `run()` 自身记录真实取值范围。
- 可用时间改为 `target_end_date + 7 天`,不再由起报日推算。
- 全表按 [0.5, 3] 重算;下文所有数字均来自 `results/causal_aci_tables.json` 与 `results/causal_aci_shared.json`。
- 尺度跨相位、跨季节连续,不重置;`ph4` 只在评分时聚合。
- `shared` 对照模式已修复仅由 `h=0` 写入 `pending` 队列并更新共享尺度(`causal_aci.py` 修复后重算)。

## Table 7A(对称在线尺度,因果时间轴)

| γ | 峰前覆盖 | 峰前 WIS | 峰后覆盖 | 峰后 WIS | 稳定覆盖 | 稳定 WIS |
|---|---:|---:|---:|---:|---:|---:|
| 原始 | 0.504 | 253.1 | 0.915 | 108.9 | 0.936 | 34.5 |
| 0.05 | 0.578 | 241.8 | 0.969 | 108.0 | 0.944 | 35.2 |
| 0.15 | 0.678 | 227.2 | 0.986 | 114.1 | 0.950 | 37.3 |
| 0.30 | 0.738 | 218.7 | 0.987 | 123.1 | 0.954 | 39.0 |

峰后不再恒为 108.8–108.9;γ=0.30 时升 13.0%。稳定期升 12.9%。

## Table 7B(对称 vs 逐分位)

| 步长 | 对称覆盖 | 对称 WIS | 逐分位覆盖 | 逐分位 WIS |
|---|---:|---:|---:|---:|
| γ=0.15 | 0.678 | 227.2 | 0.701 | 211.2 |
| γ=0.30 | 0.738 | 218.7 | 0.777 | 205.7 |

γ=0.30 时逐分位补回覆盖率缺口的 84.5%(0.273/0.323)与 WIS 缺口的 54.1%(47.5/87.7);峰后 WIS 141.6,比原始高 30.0%;对数 WIS 0.479。

## Table 2A 末行

| 校正 | 95% 覆盖 | 平均 WIS | ΔWIS | 90% 宽度 | 对数 WIS |
|---|---:|---:|---:|---:|---:|
| 在线尺度(ACI 式,γ=0.05) | 0.578 | 241.8 | −4.5% | 531 | 0.550 |

## Table 2B 的在线尺度列

| 相位 | 覆盖 | WIS |
|---|---:|---:|
| 峰前 | 0.578 | 241.8 |
| 峰后 | 0.969 | 108.0 |
| 谷底 | 0.967 | 81.0 |
| 稳定 | 0.944 | 35.2 |

谷底不再留 "—",因果版有值。

## Table 5 的在线尺度行

`0.540 / 248.7` 改为 `0.578 / 241.8`。

## Table 4 的在线尺度行

| 相位 | ΔWIS | 95% CI | Δ覆盖 | 95% CI |
|---|---:|---|---:|---|
| 峰前 | −11.3 | [−14.7, −8.3] | +0.074 | [+0.057, +0.091] |
| 峰后 | −0.9 | [−2.5, +0.6] | +0.054 | [+0.038, +0.071] |
| 稳定 | +0.6 | [+0.4, +0.9] | +0.008 | [+0.006, +0.011] |

整表以 `code/table4.py`(`seed=11`,`B=10,000`)、`results/table4.json` 为唯一来源;Fig. 2B 也读同一文件。原表没有 "稳定 · 在线尺度" 这一行,这是新增行。

## 正文替换

### 摘要

原:"...and symmetric scale adaptation reaches only 0.665 pre-peak coverage."

改为:"...and symmetric scale adaptation reaches 0.738 pre-peak coverage at the fastest step size, at the cost of a 13% rise in post-peak WIS."

### §4.2 三处

1. "the online scale update changes pre-peak coverage only to 0.540 (WIS −1.8%)" → "to 0.578 (WIS −4.5%)"。
2. "the online scale update lowers it by only 4.5 (−5.8 to −3.4)" → "by 11.3 (−14.7 to −8.3)"。
3. "The online scale update is nearly neutral after the peak (ΔWIS −0.1, interval −0.2 to +0.01)" → "close to neutral after the peak (ΔWIS −0.9, interval −2.5 to +0.6)"。

### §4.3 与 Table 5

"(0.540, 248.7)" → "(0.578, 241.8)"。

### §4.5 整节替换

> **4.5 Online scale adaptation: informative, but priced after the peak**
>
> Table 7A reports the online scale update on the real timeline: the scale is advanced once per forecast origin, an outcome enters the update only when its target week is at least one week old, and the state is not reset at phase or season boundaries. The update is therefore no longer free after the peak. At γ=0.05 the post-peak WIS is 108.0 against 108.9 for the original forecasts; at γ=0.15 it is 114.1 and at γ=0.30 it is 123.1, 13% above the original. Post-peak coverage rises to 0.969, 0.986 and 0.987, so the interval becomes wider than the phase requires. Before the peak the same sweep lifts coverage from 0.578 to 0.738 and lowers the WIS from 241.8 to 218.7, 13.6% below the original 253.1. At γ=0.30 this is 72% of the coverage gain of the location shift and 39% of its WIS gain; on the log scale the symmetric update is slightly worse than the original (0.580 against 0.559), because the width it adds is paid in relative terms.
>
> The per-quantile scale update (Table 7B) changes the balance. At γ=0.30 it reaches coverage 0.777 and WIS 205.7, which is 84% of the coverage gap and 54% of the WIS gap to the location shift, with a log WIS of 0.479. Its post-peak WIS is 141.6, 30% above the original: part of the asymmetric gain before the peak is paid after it. The conclusion that coverage can be bought with width but WIS only by moving the centre survives in a weaker form: the per-quantile update recovers most of the coverage gap and just over half of the WIS gap, and still trails the location shift on both scales.
>
> Updating one shared scale from the horizon-0 outcomes only gives lower pre-peak coverage and higher WIS than the per-horizon update at all three step sizes: 0.548 and 247.4 against 0.578 and 241.8 at γ=0.05, and 0.649 and 233.3 against 0.738 and 218.7 at γ=0.30, while its post-peak WIS rises more modestly (108.3 to 113.5). Because horizon-0 forecasts miss less often and are updated only once per origin per series, a single shared scale adapts more slowly than separate per-horizon states.
>
> ACI therefore shows three things. Adaptive scale limits the lag damage rather than removing it: the post-peak cost grows with the step size, from −0.9 WIS at γ=0.05 to +14.2 at γ=0.30. It cannot match the location shift, because it changes width and not the centre: at γ=0.30 the count WIS is 218.7 against 165.4, and the log WIS is 0.580 against 0.342, because the added width is paid on the relative scale. And the per-quantile update moves partway toward a location correction, recovering 84% of the coverage gap, while paying 30% more WIS after the peak.

### §5.1

原:"...reaches 0.665 pre-peak coverage at γ=0.30, about half of the coverage gain of the location shift, and less than a quarter of its WIS gain."

改为:"...reaches 0.738 pre-peak coverage at γ=0.30, about three quarters of the coverage gain of the location shift and 39% of its WIS gain, while raising the post-peak WIS by 13%."

同段:"recovers 54% of the coverage gap and 46% of the WIS gap" → "recovers 84% of the coverage gap and 54% of the WIS gap"。

### 结论

原:"A symmetric scale update is safe but recovers about half of the coverage gain, and a per-quantile update recovers 54% of the coverage gap and 46% of the WIS gap."

改为:"A symmetric scale update recovers about three quarters of the coverage gain at the fastest step size, but its post-peak cost grows with speed; a per-quantile update recovers 84% of the coverage gap and 54% of the WIS gap, and still trails the location shift on both scales."

### §3.2.4 方法

在更新规则后加:"The scale is advanced once per forecast origin on the real timeline. An outcome enters the update only when its target week is at least one week old; the state is not reset at phase or season boundaries, and phases are used only when scored rows are aggregated."

并把 "per-quantile (pinball) update" 的首处表述改为 "per-quantile scale adaptation (a pinball-loss update applied to each quantile, with the median fixed)"。

## 需要重画的图

- Fig. 2A:在线尺度的四相位覆盖率柱。
- Fig. 2B:自助法区间。
- Fig. 4:覆盖–WIS 前沿上的在线尺度点。
- 若 Table 7 有配套图,同步替换。

## 对论证的影响

核心主张不变且更硬:加宽能买到覆盖率(0.738),买不到 WIS(218.7 对 165.4;对数 0.580 对 0.342),并在峰后付 13% 的代价。逐分位把覆盖缺口补到 84%,但峰后代价升到 30%。原稿"峰后完全无损"必须撤回。

## 复现

```bash
python3 code/causal_aci.py          # 九种配置 + 共享 h0 对照
python3 code/causal_aci_tables.py   # Table 7A/7B/2A/2B/4/5 与自助法
```
