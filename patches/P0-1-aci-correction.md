# P0-1 修正:在线尺度更新的因果时间轴

## 问题确认

审计成立,且影响比表中数字更深。原 `aci2.py` 与后续脚本按 `target_end_date` 推进:

1. **前视**:目标周 T 的 h 期预报在 T−7h 发出,但脚本在 T 周用 y_T 更新 s[h],再把更新后的 s[h] 用于下一目标周 T+7 的 h 期预报,而那条预报在 T+7−7h 发出。h≥2 时,发报早于所用信息。
2. **阶段重置**:按 `ph4` 切片后每段把 s 重置为 1,掩盖了峰前累积的放大在峰后继续生效的代价,制造"峰后无损"的假象。

## 修正口径

单遍沿 `reference_date` 推进。起报日 t 可用的是目标周不晚于 t−7 的结果(与偏差窗的因果约束一致);h 期预报的结果在目标周 +7 天才进入更新。尺度连续跨相位、跨季累积,`ph4` 只在评分时用于聚合。裁剪维持稿中写定的 [0.5, 3],所有配置统一。

脚本:`code/causal_aci.py`(更新与评分)、`code/causal_aci_tables.py`(表与自助法)。

## 修正后的 Table 7A(对称在线尺度)

| γ | 峰前覆盖 | 峰前 WIS | 峰后覆盖 | 峰后 WIS | 稳定覆盖 | 稳定 WIS |
|---|---:|---:|---:|---:|---:|---:|
| 原始 | 0.504 | 253.1 | 0.915 | 108.9 | 0.936 | 34.5 |
| 0.05 | 0.578 | 241.8 | 0.969 | 108.0 | 0.944 | 35.2 |
| 0.15 | 0.678 | 227.1 | 0.986 | 114.3 | 0.950 | 37.4 |
| 0.30 | 0.751 | 216.3 | 0.987 | 128.1 | 0.954 | 40.8 |

与旧表的差别:峰前 0.540/0.594/0.665 → 0.578/0.678/0.751;峰后不再恒为 108.8–108.9,γ=0.30 升到 128.1(+17.6%)。

## 修正后的 Table 7B(对称 vs 逐分位)

| 步长 | 对称覆盖 | 对称 WIS | 逐分位覆盖 | 逐分位 WIS |
|---|---:|---:|---:|---:|
| γ=0.15 | 0.678 | 227.1 | 0.702 | 209.9 |
| γ=0.30 | 0.751 | 216.3 | 0.796 | 197.5 |

γ=0.30 时逐分位补回覆盖率缺口的 90%(0.292/0.323)与 WIS 缺口的 63%(55.6/87.7);峰后 WIS 156.8(原始 108.9)。

## 修正后的 Table 2A 末行

| 校正 | 95% 覆盖 | 平均 WIS | ΔWIS | 90% 宽度 | 对数 WIS |
|---|---:|---:|---:|---:|---:|
| 在线尺度(ACI 式,γ=0.05) | 0.578 | 241.8 | −4.5% | 531 | 0.550 |

旧行为 0.540 / 248.7 / −1.8% / 479 / 0.554。对数 WIS 0.554 本身也与任何一次运行不符,一并改为 0.550。

## 修正后的 Table 4 在线尺度行

| 相位 | ΔWIS | 95% CI | Δ覆盖 | 95% CI |
|---|---:|---|---:|---|
| 峰前 | −11.3 | [−14.7, −8.2] | +0.074 | [+0.057, +0.091] |
| 峰后 | −0.9 | [−2.5, +0.6] | +0.054 | [+0.038, +0.072] |
| 稳定 | +0.64 | [+0.44, +0.86] | +0.0085 | [+0.0057, +0.0112] |

旧的峰前 −4.5 [−5.8, −3.4]、峰后 −0.1 [−0.2, +0.01]、稳定 +0.3 全部作废。

## 正文需要改的句子

### 摘要

原:"...and symmetric scale adaptation reaches only 0.665 pre-peak coverage."

改为:"...and symmetric scale adaptation reaches 0.751 pre-peak coverage at the fastest step size, at the cost of a 17.6% rise in post-peak WIS."

### §4.5 第一段

原:"It does not damage the phases in which the location shift fails: the post-peak WIS stays at 108.8–108.9 for all three step sizes and the post-peak coverage between 0.914 and 0.920. Raising γ from 0.05 to 0.30 lifts the pre-peak coverage from 0.540 to 0.665 and lowers the pre-peak WIS from 248.7 to 232.7, which is 8.1% below the original 253.1. This is about half of the coverage gain of the location shift and less than a quarter of its WIS gain."

改为:"The cost after the peak depends on the step size. At γ=0.05 the post-peak WIS is 108.0 against 108.9 for the original forecasts; at γ=0.15 it is 114.3 and at γ=0.30 it is 128.1, a rise of 17.6%. Coverage after the peak is 0.969, 0.986 and 0.987, so the interval is increasingly wider than the phase requires. Before the peak the same sweep lifts coverage from 0.578 to 0.751 and lowers WIS from 241.8 to 216.3, which is 14.5% below the original 253.1. At γ=0.30 this is 76% of the coverage gain of the location shift and 42% of its WIS gain."

### §4.5 第二段(对称与逐分位)

原:"The conclusion that coverage can be bought with width, but WIS only by moving the centre, holds for the symmetric update examined so far; the final paragraph of this section qualifies it."

保留,但后半段的数字改为 0.678/227.1 与 0.751/216.3、0.702/209.9 与 0.796/197.5;把"recovers 46% of the WIS gap and 54% of the coverage gap"改为"recovers 63% of the WIS gap and 90% of the coverage gap"。

### §4.5 末段

原:"ACE... It cannot repair the one-sided location bias, because it changes width and not the centre; even at the top speed it recovers only half of the coverage gap."

改为:"Adaptive scale limits the lag damage rather than removing it: the post-peak cost grows with the step size, from −0.9 WIS at γ=0.05 to +19.2 at γ=0.30. It cannot match the location shift, because it changes width and not the centre: at γ=0.30 the count-scale WIS is 216.3 against 165.4, and the log-scale WIS is 0.598 against 0.342, because the added width is paid on the relative scale."

### §5.1

原:"...reaches 0.665 pre-peak coverage at γ=0.30, about half of the coverage gain of the location shift, and less than a quarter of its WIS gain."

改为:"...reaches 0.751 pre-peak coverage at γ=0.30, about three quarters of the coverage gain of the location shift and 42% of its WIS gain, while raising the post-peak WIS by 17.6%."

同段"recovers 54% of the coverage gap and 46% of the WIS gap"改为"recovers 90% of the coverage gap and 63% of the WIS gap"。

### 结论

原:"A symmetric scale update is safe but recovers about half of the coverage gain, and a per-quantile update recovers 54% of the coverage gap and 46% of the WIS gap."

改为:"A symmetric scale update recovers about three quarters of the coverage gain at the fastest step size, but its post-peak cost grows with speed; a per-quantile update recovers 90% of the coverage gap and 63% of the WIS gap, and still trails the location shift on both scales."

### §3.2.4 方法

在更新规则后加一句:"The state is advanced once per forecast origin on the real timeline. An outcome enters the update only when its target week is at least one week old, and the scale is not reset at phase boundaries; phases are used only when scored rows are aggregated."

## 需要重画的图

- Fig. 2B 与 Fig. 4 中的 ACI 点来自旧脚本,需用 `causal_aci.py` 的输出重画。
- Table 7 对应的条形若有图,同样替换。

## 对论证的影响

核心主张不变,而且更硬:加宽能买到覆盖率(0.751),但买不到 WIS(216.3 对 165.4),并且在峰后付代价;位置平移在两种尺度上都更便宜。变的是程度:ACI 比原稿强,原稿"峰后完全无损"的说法必须撤回。

## 复现

```bash
python3 code/causal_aci.py          # 九种配置的相位汇总
python3 code/causal_aci_tables.py   # Table 7A/7B、Table 2A 行、Table 4 行、自助法
```
