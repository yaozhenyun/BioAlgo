"""Render a completed native-score comparison without changing its metrics."""
import json
from pathlib import Path
import sys

run = Path(sys.argv[1]).resolve()
comparison = sys.argv[2] if len(sys.argv)>2 else 'comparison'
result = json.loads((run/comparison/'result.json').read_text())
assert result['status']=='completed'
scores = {}
for row in result['scores']:
    scores.setdefault(row['Method'],{})[row['Metric']] = row['Value']
metrics = ('PCC','Gain_AUC','Loss_AUC')
conclusion = ('本次匹配范围内，CopyKAT 三个主指标均高于当前 Bioalgo-a7；当前候选没有达到超过 CopyKAT 的要求。'
              if all(scores['CopyKAT'][k]>scores['Bioalgo-a7'][k] for k in metrics)
              else '请分别查看三个主指标；本表不自动授予完整范围的算法合格结论。')
lines = [
    '# P6：CopyKAT 与 bioalgo 的匹配范围比较',
    '',
    '使用官方 CopyKAT 1.2.5，完整输入 3,712 个点位、19,755 个基因；不向推理提供 DNA 真值。',
    '三个方法的分数均在 CopyKAT 实际保留的相同非参考点位、相同基因与共同 100 kb 区间上重新计算。',
    '',
    conclusion,
    '',
    '| 方法 | PCC | Gain AUC | Loss AUC | 平均 AUC |',
    '|---|---:|---:|---:|---:|',
]
for method in ('CopyKAT','Bioalgo-a7','Pooled-v4-1'):
    s = scores[method]
    assert all(s.get(k) is not None for k in ('PCC','Gain_AUC','Loss_AUC'))
    avg = (s['Gain_AUC']+s['Loss_AUC'])/2
    lines.append(f"| {method} | {s['PCC']:.6f} | {s['Gain_AUC']:.6f} | {s['Loss_AUC']:.6f} | {avg:.6f} |")
lines += [
    '',
    '## 覆盖范围',
    '',
    f"- 非参考点位：{result['spots_retained']} / {result['spots_eligible']}（{result['eligible_spot_coverage_fraction']:.1%}）。",
    f"- 基因：{result['genes_retained']} / {result['genes_input']}。",
    f"- 共同区间：{result['common_bins']} / {result['full_gene_domain_bins']}（{result['bin_coverage_fraction']:.1%}）；分母为原始输入基因与 DNA 可对齐的区间，不是历史 a7 评分区间数。",
    f"- 最终输出中保留的输入参考点位：{result['reference_spots_retained']} / 1234。",
    '',
    '## 解释边界',
    '',
    '- CopyKAT 默认过滤的数据不补零；本表不能替代原始完整范围的验收。',
    '- CopyKAT 使用官方提供参考时推荐的 gene-by-cell 中间结果，尺度不是 log2；不比较 RMSE 或固定幅度阈值的 F1。',
    '- 这是之前用过的单个 P6 患者，不能代表独立患者泛化或 WGD 准确率。',
    '- 历史 a7 验收不改写；当前自动开发配置仍使用旧基线。模拟器的人工基因尚不兼容 CopyKAT。',
    '- 全部参数与输出选择在读取本次 DNA 分数前固定；本次未调用大模型。',
    '',
    '## 复核文件',
    '',
    '- `protocol.json`、`scoring-plan.json`、`scoring-plan-v2.json`：预先固定的输入、参数及比较规则。v2 仅修正有效性检查误包含未选中基因的问题，修复前尚未计算 DNA 分数。',
    '- `callability-inspection.json`：选定点位与基因上的三种方法均有完整有效预测。',
    '- `container-terminal.json`、`inference.log`：实际容器退出状态和完整日志。',
    f'- `{comparison}/result.json`：主指标、覆盖率及文件哈希。',
    f'- `{comparison}/*.profile.tsv`、`{comparison}/aligned_cn.tsv`：匹配范围的预测与 DNA 对齐结果。',
    f'- `{comparison}/metrics_long_format.tsv`：上游输出的全部指标，阈值扫描指标仅作探索。',
]
with (run/'REPORT.md').open('x',encoding='utf-8') as output:
    output.write('\n'.join(lines)+'\n')
print(str(run/'REPORT.md'))
