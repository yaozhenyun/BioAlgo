"""Replay frozen P2 CopyKAT outputs against provisional DNA; no inference/tuning."""
import argparse
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from bioalgo.real_benchmark import upstream, checked_facets_truth
from bioalgo.util import sha256, write_json
from audit_p6_dna_mapping import overlap_map, rank_auc


def read(path):
    return json.loads(Path(path).read_text())


def metrics(frame, method, calc_auc):
    pred = frame[method + '_CN_Score'].to_numpy()
    gt, event = frame.GT_Score.to_numpy(), frame.GT_Event.to_numpy()
    assert len(frame) > 2 and np.isfinite(np.r_[pred, gt, event]).all()
    scores = {'PCC': float(pearsonr(pred, gt).statistic),
              'Spearman_CC': float(spearmanr(pred, gt).statistic),
              'Gain_AUC': float(calc_auc(event == 1, pred)),
              'Loss_AUC': float(calc_auc(event == -1, -pred))}
    independent = {'PCC': float(np.corrcoef(pred, gt)[0, 1]),
                   'Spearman_CC': float(np.corrcoef(pd.Series(pred).rank(), pd.Series(gt).rank())[0, 1]),
                   'Gain_AUC': rank_auc(event == 1, pred),
                   'Loss_AUC': rank_auc(event == -1, -pred)}
    errors = []
    for key, value in scores.items():
        if not np.isfinite(value):
            assert independent[key] is None or not np.isfinite(independent[key])
            scores[key] = None
        else:
            errors.append(abs(value - independent[key]))
    assert max(errors, default=0) < 1e-10
    return scores, max(errors, default=0)


def direct_dna(vcf):
    rows = []
    for line in vcf.read_text().splitlines():
        if line.startswith('#') or not line:
            continue
        f = line.split('\t')
        info = dict(x.split('=', 1) for x in f[7].split(';') if '=' in x)
        total = int(info['TCN_EM'])
        rows.append((f[0].removeprefix('chr'), int(f[1]), int(info['END']), total,
                     np.log2(max(total, .1) / 2), int(np.sign(total - 2))))
    return pd.DataFrame(rows, columns=['Chromosome', 'Start', 'End', 'TCN', 'score', 'event'])


def touched_bins(frame, sizes, bin_size=100000):
    result = set()
    for r in frame.itertuples():
        if r.Chromosome not in sizes:
            continue
        for index in range(max(0, r.Start) // bin_size,
                           (min(r.End, sizes[r.Chromosome]) - 1) // bin_size + 1):
            result.add(f'chr{r.Chromosome}_{index}')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    run, out = args.run.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    # Written before any RNA/DNA metric calculation, after inference and known DNA QC.
    plan = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'P2 provisional matched patient-level bulk DNA concordance',
        'timing': 'Post-inference analysis plan; DNA fit QC already known; before first P2 DNA scores',
        'inference_run': str(run), 'inference_reruns': 0,
        'source_script_sha256': sha256(Path(__file__)),
        'independent_audit_helper_sha256': sha256(Path(__file__).with_name('audit_p6_dna_mapping.py')),
        'primary_population': 'All CopyKAT-retained tissue spots; no independent tumor labels',
        'secondary_population': 'Retained spots with original CopyKAT aneuploid label; no DNA-based selection',
        'output': 'Frozen raw gene-by-cell native centered log Freeman-Tukey; no amplitude conversion',
        'aggregation': 'Unweighted spot mean per gene; fixed pinned input gene coordinates',
        'grid': 'Pinned ST-CNABench hg38 autosomes, 100000 bp; unweighted mean of overlapping gene/segment scores',
        'dna': 'Original FACETS TCN; log2(max(TCN,0.1)/2); gain TCN>2, loss TCN<2; dominant-overlap event per bin',
        'coordinate_policy': 'Exact P6 native FACETS POS-as-start handling, no silent boundary correction',
        'primary_metrics': ['PCC', 'Gain_AUC', 'Loss_AUC'],
        'secondary_metrics': ['Spearman_CC'],
        'sensitivity': 'Also report excluding every bin touching any TCN=0 segment; retain full reference primary scores',
        'shared_domain': 'Additionally report all three sections on their common bin intersection',
        'missing': 'Exclude missing genes/bins; no zero filling',
        'unsupported': ['spot tumor/normal accuracy', 'absolute CN accuracy', 'WGD accuracy', 'fixed-threshold F1', 'RMSE'],
        'threshold_tuning': False, 'formal_ground_truth_accepted': False,
    }
    write_json(out / 'scoring-plan.json', plan)
    (out / 'score_copykat_p2.used.py').write_bytes(Path(__file__).read_bytes())
    execution = read(run / 'execution.json')
    verification = read(run / 'review/verification.json')
    assert execution['status'] == 'completed' and verification['status'] == 'verified_completed'
    source = upstream(ROOT)
    mapping_fn = importlib.import_module('st_cnabench.evaluate.tasks.cna_profile.mapping').run_mapping
    load_facets = importlib.import_module('st_cnabench.evaluate.utils.io').load_facets
    calc_auc = importlib.import_module('st_cnabench.evaluate.utils.metrics').calc_auc
    sizes = {str(k): v for k, v in importlib.import_module('st_cnabench.evaluate.utils.constants').CHR_SIZES_HG38.items()}
    sections, aligned_sections, evidence, audit = [], {}, {}, []
    dna = None
    for n in (1, 2, 3):
        sid, sub = f'P2_ST_rep{n}', run / f'rep{n}'
        target = out / f'rep{n}'
        target.mkdir()
        protocol = read(sub / 'protocol.json')
        terminal = next(x for x in execution['sections'] if x['section_id'] == sid)
        verified = next(x for x in verification['sections'] if x['section_id'] == sid)
        assert sha256(sub / 'protocol.json') == terminal['protocol_sha256']
        assert terminal['container_state']['ExitCode'] == 0 and not terminal['container_state']['OOMKilled']
        assert protocol['section_id'] == sid and not protocol['dna_given_to_inference']
        for name, digest in protocol['input_files'].items():
            assert sha256(sub / 'input' / name) == digest, name
        assert sha256(Path(protocol['observation'])) == protocol['observation_sha256']
        mapping = pd.read_csv(sub / 'input/gene_mapping.tsv', sep='\t', dtype={'chromosome': str})
        assert mapping.gene_id.is_unique and (mapping.decision == 'retained').all()
        full_domain = mapping.rename(columns={'chromosome': 'Chromosome', 'start': 'Start', 'end': 'End', 'gene_id': 'ID'})
        spots = (sub / 'input/spots.txt').read_text().splitlines()
        called_path = sub / 'output/called_spots.txt'
        called = called_path.read_text().splitlines()
        names = [f'{sid}_copykat_raw_results_gene_by_cell.txt', f'{sid}_copykat_prediction.txt',
                 'profile_native_all_retained_tissue.tsv', 'called_spots.txt']
        for name in names:
            assert sha256(sub / 'output' / name) == verified['output_files'][name]['sha256'], name
        raw = pd.read_csv(sub / 'output' / names[0], sep='\t')
        labels = pd.read_csv(sub / 'output' / names[1], sep='\t')
        assert labels['cell.names'].is_unique and set(labels['cell.names']) == set(spots)
        assert raw.ensembl_gene_id.is_unique and set(raw.ensembl_gene_id) <= set(mapping.gene_id)
        assert len(called) == len(set(called)) and set(called) <= set(spots)
        assert [c for c in raw if c in set(spots)] == called
        score_matrix = raw[called].to_numpy(float)
        assert np.isfinite(score_matrix).all()
        aneuploid = [s for s in called if s in set(labels.loc[labels['copykat.pred'] == 'aneuploid', 'cell.names'])]
        assert aneuploid
        profiles = {}
        for method, population in [('AllTissue', called), ('AneuploidSubset', aneuploid)]:
            profile = pd.DataFrame({'ID': raw.ensembl_gene_id,
                                    'CN_Score': raw[population].mean(axis=1).to_numpy()})
            profile = profile.merge(full_domain[['ID', 'Chromosome', 'Start', 'End']], on='ID', validate='one_to_one')
            assert len(profile) == len(raw) and (profile.End > profile.Start).all()
            profiles[method] = profile
            profile.to_csv(target / f'{method}.profile.tsv', sep='\t', index=False)
            (target / f'{method}.spots.txt').write_text('\n'.join(population) + '\n')
        original = pd.read_csv(sub / 'output/profile_native_all_retained_tissue.tsv', sep='\t')
        original = original.set_index('ensembl_gene_id').loc[raw.ensembl_gene_id]
        assert np.allclose(original.CN_Score, profiles['AllTissue'].CN_Score, atol=1e-12, rtol=1e-12)
        truth_manifest = ROOT / f'data/st_cnabench/truth/P2_facets/{sid}_full.truth.json'
        tm, vcf = checked_facets_truth(truth_manifest, require_minor=False)
        assert tm['patient_id'] == 'P2' and tm['dataset_id'] == sid + '_full'
        assert tm['observation_manifest_sha256'] == protocol['observation_sha256']
        assert tm['scientific_status'] == 'provisional_low_purity_not_accepted_ground_truth'
        if dna is None:
            dna = direct_dna(vcf)
            dna_hash = sha256(vcf)
            truth_bins = touched_bins(dna, sizes)
            zero_bins = touched_bins(dna.loc[dna.TCN == 0], sizes)
            gt = load_facets(str(vcf)).drop(columns=['LOH_Status'])
            gt.to_csv(out / 'DNA_total_copy_profile.tsv', sep='\t', index=False)
            dna.to_csv(out / 'DNA_segments_independent.tsv', sep='\t', index=False)
        else:
            assert sha256(vcf) == dna_hash
        aligned = mapping_fn({'CN_Profile': {'GT': gt, **profiles}}, bin_size=100000)['CN_Profile']
        aligned.to_csv(target / 'aligned_cn.tsv', sep='\t', index=False)
        # Independent direct overlaps, not native PyRanges mapping.
        expected_gt = overlap_map(dna, aligned, 'score')
        expected_event = overlap_map(dna, aligned, 'event', dominant=True)
        errors = {'GT_Score': float(np.max(np.abs(expected_gt - aligned.GT_Score))),
                  'GT_Event': float(np.max(np.abs(expected_event - aligned.GT_Event)))}
        for method, profile in profiles.items():
            expected = overlap_map(profile, aligned, 'CN_Score')
            errors[method] = float(np.max(np.abs(expected - aligned[method + '_CN_Score'])))
        assert max(errors.values()) < 1e-12, errors
        input_bins = touched_bins(full_domain, sizes) & truth_bins
        predicted_bins = touched_bins(profiles['AllTissue'], sizes) & truth_bins
        assert set(aligned.BinID) == predicted_bins and predicted_bins <= input_bins
        aligned['Touches_TCN0'] = aligned.BinID.isin(zero_bins)
        aligned.to_csv(target / 'aligned_cn.tsv', sep='\t', index=False)
        aligned_sections[sid] = aligned
        sections.append({'section_id': sid, 'input_spots': len(spots), 'retained_spots': len(called),
                         'aneuploid_spots': len(aneuploid), 'input_genes': len(mapping), 'retained_genes': len(raw),
                         'truth_bins': len(truth_bins), 'input_gene_truth_bins': len(input_bins),
                         'scored_bins': len(aligned), 'truth_bin_coverage': len(aligned) / len(truth_bins),
                         'input_gene_bin_coverage': len(aligned) / len(input_bins),
                         'bins_touching_TCN0': int(aligned.Touches_TCN0.sum())})
        audit.append({'section_id': sid, 'mapping_max_absolute_errors': errors})
        evidence[sid] = {'protocol_sha256': sha256(sub / 'protocol.json'),
                         'truth_manifest_sha256': sha256(truth_manifest), 'truth': tm,
                         'source_outputs': {name: sha256(sub / 'output' / name) for name in names},
                         'gene_mapping_sha256': sha256(sub / 'input/gene_mapping.tsv')}
        print(f'{sid}: verified and aligned {len(aligned)} bins', flush=True)
    common = set.intersection(*(set(x.BinID) for x in aligned_sections.values()))
    rows, max_metric_error = [], 0
    for sid, aligned in aligned_sections.items():
        for domain, frame in [('section_retained_domain', aligned),
                              ('exclude_TCN0_overlap_sensitivity', aligned.loc[~aligned.Touches_TCN0]),
                              ('three_section_common_domain', aligned.loc[aligned.BinID.isin(common)])]:
            for method in ('AllTissue', 'AneuploidSubset'):
                values, error = metrics(frame, method, calc_auc)
                max_metric_error = max(max_metric_error, error)
                rows.append({'section_id': sid, 'population': method, 'domain': domain,
                             'bins': len(frame), 'gain_bins': int((frame.GT_Event == 1).sum()),
                             'loss_bins': int((frame.GT_Event == -1).sum()),
                             'neutral_bins': int((frame.GT_Event == 0).sum()), **values})
    scores = pd.DataFrame(rows)
    scores.to_csv(out / 'scores.tsv', sep='\t', index=False)
    pd.DataFrame(sections).to_csv(out / 'coverage.tsv', sep='\t', index=False)
    result = {'status': 'completed_provisional_reference', 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
              'scores': rows, 'coverage': sections, 'common_section_bins': len(common),
              'dna_vcf_sha256': dna_hash, 'dna_segments': len(dna), 'zero_copy_segments': int((dna.TCN == 0).sum()),
              'truth_bins': len(truth_bins), 'truth_bins_touching_TCN0': len(zero_bins),
              'upstream_directory': str(source), 'evidence': evidence,
              'scoring_plan_sha256': sha256(out / 'scoring-plan.json'),
              'execution_sha256': sha256(run / 'execution.json'),
              'source_verification_sha256': sha256(run / 'review/verification.json'),
              'independent_audit': {'status': 'passed', 'mapping': audit,
                                    'metric_comparisons': len(rows) * 4, 'max_metric_error': max_metric_error},
              'formal_ground_truth_accepted': False, 'historical_reports_changed': False,
              'inference_reruns': 0, 'plan': plan}
    write_json(out / 'result.json', result)
    plot(scores, out)
    report(result, out)
    write_json(out / 'artifact-hashes.json', {str(x.relative_to(out)): sha256(x) for x in sorted(out.rglob('*')) if x.is_file()})
    print(scores.to_string(index=False), flush=True)


def plot(scores, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout='constrained')
    main = scores.loc[scores.domain == 'section_retained_domain']
    for ax, metric in zip(axes, ['PCC', 'Gain_AUC', 'Loss_AUC']):
        for i, (pop, color) in enumerate([('AllTissue', '#2166ac'), ('AneuploidSubset', '#d6604d')]):
            vals = main.loc[main.population == pop, metric].to_numpy()
            bars = ax.bar(np.arange(3) + (i - .5) * .34, vals, width=.34, color=color,
                          label='All retained tissue' if i == 0 else 'CopyKAT aneuploid subset')
            ax.bar_label(bars, fmt='%.3f', fontsize=9, padding=3)
        ax.set_xticks(np.arange(3), ['rep1', 'rep2', 'rep3'])
        ax.set_title(metric.replace('_', ' '))
        ax.axhline(0 if metric == 'PCC' else .5, color='gray', linestyle='--', linewidth=1)
        ax.set_ylim(min(-.12, main[metric].min() - .12) if metric == 'PCC' else 0, 1)
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=2, frameon=False)
    fig.suptitle('P2 CopyKAT vs provisional FACETS reference\nSection-specific retained gene domains; 100 kb autosomal bins', fontsize=13)
    fig.savefig(out / 'P2_DNA_concordance.png', dpi=180)
    fig.savefig(out / 'P2_DNA_concordance.pdf')
    plt.close(fig)


def report(result, out):
    lines = ['# P2 CopyKAT DNA 一致性评分', '',
             'Takeaway: P2 三张切片已完成 CopyKAT 与暂定 FACETS 参考的 CNA 一致性评分，尚不能视为通过验证的模型准确率。', '',
             '本次复用已完成的三张 P2 切片 CopyKAT 输出，与同一患者的配对肿瘤/正常 WES FACETS 结果比较。'
             '评分已完成，并用独立区间重叠和秩统计核验了计算。主结果使用全部保留组织 spots 的平均信号。'
             '另报告算法预测非整倍体子集、去除零拷贝段覆盖区域和三切片共同区域的敏感性分析。'
             '由于 DNA 拟合质量及组织对应仍有不确定性，这些结果只能说明与当前参考的一致程度。'
             '下一步应先复核 DNA 拟合及独立肿瘤区域，再进行正式准确性验证。', '',
             '## 科学问题与运行状态', '',
             '目标是评估相对 CNA 轮廓与匹配 bulk DNA 的一致性。仅评分，未重新运行或调整 CopyKAT。'
             '三个切片属于同一患者，不是三个独立患者。评分计划在本次首次 DNA 分数计算前保存，'
             '但在推理完成且 DNA QC 疑点已知之后制定，不声称是独立盲测。', '',
             '## 主结果：全部保留组织 spots', '',
             '| 切片 | spots | 基因 | 有效 100 kb bins | DNA bins 覆盖率 | PCC | 增益 AUC | 缺失 AUC |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in result['coverage']:
        r = next(r for r in result['scores'] if r['section_id'] == c['section_id'] and r['population'] == 'AllTissue' and r['domain'] == 'section_retained_domain')
        lines.append(f"| {c['section_id']} | {c['retained_spots']}/{c['input_spots']} | {c['retained_genes']}/{c['input_genes']} | {c['scored_bins']} | {c['truth_bin_coverage']:.2%} | {r['PCC']:.6f} | {r['Gain_AUC']:.6f} | {r['Loss_AUC']:.6f} |")
    lines += ['', 'PCC 的范围为 −1 到 1；越接近 1，连续信号正相关越强。AUC 的随机排序参考值为 0.5；'
              '它不是正确预测百分比。增益和缺失分别采用 one-vs-rest AUC，缺失以负的 RNA 信号排序。'
              '不把 AUC 或 PCC 转成准确率百分比。', '', '## 敏感性分析', '',
              '| 切片 | spots 聚合 | 评分区域 | bins | gain/loss/neutral bins | PCC | 增益 AUC | 缺失 AUC |',
              '|---|---|---|---:|---|---:|---:|---:|']
    for r in result['scores']:
        if r['population'] == 'AllTissue' and r['domain'] == 'section_retained_domain':
            continue
        pop = '全部组织' if r['population'] == 'AllTissue' else '预测非整倍体'
        domain = {'section_retained_domain': '切片自身保留域', 'exclude_TCN0_overlap_sensitivity': '排除触及 TCN=0 的 bins', 'three_section_common_domain': '三切片共同 bins'}[r['domain']]
        def fmt(v):
            return 'NA' if v is None else f'{v:.6f}'
        lines.append(f"| {r['section_id']} | {pop} | {domain} | {r['bins']} | {r['gain_bins']}/{r['loss_bins']}/{r['neutral_bins']} | {fmt(r['PCC'])} | {fmt(r['Gain_AUC'])} | {fmt(r['Loss_AUC'])} |")
    lines += ['', '预测非整倍体子集来自原始 CopyKAT 标签，未利用 DNA 分数挑选 spots，不能代替独立肿瘤标注。'
              '去除零拷贝段仅用于诊断参考敏感性，不代表这些段已被证实错误，也不修订原始 VCF。'
              '全部结果均保留，不按最高分选择最终口径。', '', '## 方法与核验', '',
              '- 沿用 P6 的固定 ST-CNABench hg38 常染色体 100 kb 网格及指标定义；不代表算法具备 100 kb 生物学分辨率。',
              '- RNA 使用原生 raw gene-by-cell 信号，每个基因对选中 spots 取均值；区间按所有重叠基因等权平均，非重叠长度加权。',
              '- DNA 使用 log2(max(TCN, 0.1)/2)，TCN>2 为增益、<2 为缺失；跨段 bin 的连续信号取段均值，事件取重叠最长段。',
              '- 保留 P6 上游 FACETS POS 直接作为 Start 的实现；未悄悄更正其与 VCF 1-based 定义的边界差异。',
              '- 过滤基因、spots 和无覆盖 bins 为缺失，不填零；未知 minor CN 不进入本次总拷贝评分。',
              f"- DNA 常染色体覆盖 {result['truth_bins']} bins；三切片共同评分域 {result['common_section_bins']} bins。",
              f"- 独立重叠运算核验 DNA/RNA 映射；{result['independent_audit']['metric_comparisons']} 次相关性及秩 AUC 比较通过，最大差 {result['independent_audit']['max_metric_error']:.3g}。", '',
              '## 限制与解释', '',
              'FACETS 纯度约 27.55%，258 段中有 123 段 TCN=0，拟合尚未验收。参考可能不可靠，'
              'bulk DNA 与三张空间切片的肿瘤区域和克隆组成也不一定相同；分数不能单独区分算法错误与参考/取材不一致。'
              'rep2、rep3 的 CopyKAT 自动基线曾有低置信度和未收敛提示。'
              '每张切片主评分的基因覆盖域不同，跨切片比较还应看共同域；P6 的平台、正常参考信息和评分域不同，不能直接排名。'
              'RNA 原生单位不是整数 CN 或 log2 ratio，因此未计算 RMSE、固定阈值 F1 或三分类 accuracy。'
              '无独立 spot 肿瘤/正常真值及 WGD 真值，不提供这些任务的准确率。', '',
              '## 文件与溯源', '',
              '- 结果：`scores.tsv`、`coverage.tsv`、各 rep 目录中的 profile、spot 列表及 `aligned_cn.tsv`。',
              '- QC 与可视化：`P2_DNA_concordance.png` / `.pdf`，独立核验结果位于 `result.json`。',
              '- 溯源：`scoring-plan.json`、`score_copykat_p2.used.py`、`result.json` 输入哈希和 `artifact-hashes.json`。',
              '- 解读：本报告；原推理报告和 FACETS 结果保持原样。', '',
              '官方输出选择依据：[CopyKAT README](https://github.com/navinlabcode/copykat#key-updates-in-current-version-125)。'
              '项目实际使用固定提交及本地校验的 ST-CNABench 源码，未随在线版本变化。', '',
              '## 下一步', '', '优先复核 FACETS 的纯度/倍性及零拷贝段，再用独立病理/区域标注确定 RNA 肿瘤聚合域。'
              '当前结果不能用作 WGD 验证或模型通过标准。']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
