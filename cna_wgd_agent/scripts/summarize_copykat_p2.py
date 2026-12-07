"""Verify completed official P2 outputs and write a descriptive, non-DNA-scored report."""
import argparse
import datetime as dt
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bioalgo.observations import ObservationReader
from bioalgo.util import sha256, write_json


def canonical_spot(value, allowed):
    if value in allowed:
        return value
    # R make.names prefixes numeric-leading ST grid IDs with X in some outputs.
    if re.fullmatch(r'X\d+x\d+', value) and value[1:] in allowed:
        return value[1:]
    raise ValueError(f'Unknown returned spot: {value}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    execution = json.loads((root/'execution.json').read_text())
    assert execution['status'] == 'completed' and len(execution['sections']) == 3
    destination = root/'review'
    destination.mkdir(exist_ok=False)
    summaries, frames, native_maps = [], [], []
    for rep, entry in enumerate(execution['sections'], 1):
        run = root/f'rep{rep}'
        section = f'P2_ST_rep{rep}'
        protocol = json.loads((run/'protocol.json').read_text())
        assert sha256(run/'protocol.json') == entry['protocol_sha256']
        state = json.loads((run/'container-terminal.json').read_text())[0]
        assert state['State']['ExitCode'] == 0 and not state['State']['OOMKilled'] and not state['State']['Running']
        assert state['Image'] == protocol['image']
        assert state['HostConfig']['NetworkMode'] == 'none'
        assert {m['Destination'] for m in state['Mounts']} <= {'/input', '/work', '/tmp'}
        for filename, digest in protocol['input_files'].items():
            assert sha256(run/'input'/filename) == digest
        out = run/'output'
        assert (out/'inference_completed.txt').read_text().strip() == 'completed'
        with ObservationReader(protocol['observation']) as reader:
            spots = reader.axes['spot_ids'].astype(str)
            coords = reader.axes['coordinates'].copy()
            gene_ids = set(reader.axes['gene_ids'].astype(str))
            assert not reader.axes['reference_mask'].any()
        allowed = set(spots)
        raw_path = out/f'{section}_copykat_raw_results_gene_by_cell.txt'
        raw = pd.read_csv(raw_path, sep='\t')
        native_columns = list(raw.columns[7:])
        kept = [canonical_spot(c, allowed) for c in native_columns]
        assert len(kept) == len(set(kept)) > 0
        assert raw.ensembl_gene_id.is_unique and set(raw.ensembl_gene_id) <= gene_ids
        scores = raw[native_columns].to_numpy(float)
        assert np.isfinite(scores).all()
        profile = pd.read_csv(out/'profile_native_all_retained_tissue.tsv', sep='\t')
        assert list(profile.ensembl_gene_id) == list(raw.ensembl_gene_id)
        assert np.allclose(profile.CN_Score, scores.mean(axis=1), rtol=1e-8, atol=1e-10)
        assert (profile.N_Called == len(kept)).all() and (profile.N_Eligible == len(spots)).all()
        prediction = pd.read_csv(out/f'{section}_copykat_prediction.txt', sep='\t', dtype=str)
        assert {'cell.names', 'copykat.pred'} <= set(prediction.columns)
        prediction['spot_id'] = [canonical_spot(s, allowed) for s in prediction['cell.names']]
        assert prediction.spot_id.is_unique
        output_genes = raw.shape[0]
        del raw, scores
        final_path = out/f'{section}_copykat_final_results_bin_by_cell.txt'
        total_bins, final_columns = 0, None
        for chunk in pd.read_csv(final_path, sep='\t', chunksize=512):
            returned = [canonical_spot(s, allowed) for s in chunk.columns[3:]]
            assert len(returned) == len(set(returned)) and set(returned) == set(kept)
            assert np.isfinite(chunk.iloc[:,3:].to_numpy(float)).all()
            assert np.isfinite(chunk[['chrom', 'chrompos', 'abspos']].to_numpy(float)).all()
            total_bins += len(chunk)
            final_columns = returned
        assert total_bins > 0
        aligned = pd.DataFrame({'section_id': section, 'spot_id': spots,
                                'pixel_x': coords[:,0], 'pixel_y': coords[:,1],
                                'raw_CNA_retained': np.isin(spots, kept)})
        aligned = aligned.merge(prediction[['spot_id', 'cell.names', 'copykat.pred']], on='spot_id', how='left', validate='one_to_one')
        aligned['copykat.pred'] = aligned['copykat.pred'].fillna('not.returned')
        aligned.to_csv(destination/f'{section}.spot_predictions.tsv', sep='\t', index=False)
        maps = pd.DataFrame({'section_id':section, 'native_raw_column':native_columns, 'spot_id':kept})
        native_maps.append(maps)
        frames.append(aligned)
        logs = (run/'inference.log').read_text(errors='replace').splitlines()
        notices = [line for line in logs if re.search(r'warn|low quality|low data|low confidence|unclassified|not converg', line, re.I)]
        start = dt.datetime.fromisoformat(entry['started_at_utc'])
        finish = dt.datetime.fromisoformat(entry['completed_at_utc'])
        summaries.append(dict(section_id=section, input_spots=len(spots), retained_spots=len(kept),
            filtered_spots=len(spots)-len(kept), input_genes=len(gene_ids), retained_genes=output_genes,
            final_genomic_bins=total_bins, label_counts=aligned['copykat.pred'].value_counts().to_dict(),
            started_at_utc=entry['started_at_utc'], completed_at_utc=entry['completed_at_utc'],
            elapsed_seconds=(finish-start).total_seconds(), notices=notices,
            profile_roundtrip_matches_raw_mean=True, all_raw_and_final_values_finite=True,
            container_exit_code=0, OOMKilled=False,
            output_files={p.name:dict(bytes=p.stat().st_size, sha256=sha256(p)) for p in sorted(out.iterdir()) if p.is_file()}))
    combined = pd.concat(frames, ignore_index=True)
    assert not combined[['section_id','spot_id']].duplicated().any()
    combined.to_csv(destination/'P2_all_sections.spot_predictions.tsv', sep='\t', index=False)
    pd.concat(native_maps, ignore_index=True).to_csv(destination/'native_spot_mapping.tsv', sep='\t', index=False)
    labels = sorted(combined['copykat.pred'].unique())
    palette = {'diploid':'#3b82a0', 'aneuploid':'#d95f52', 'not.defined':'#b7b7b7', 'not.returned':'#dddddd'}
    for label in labels:
        if label not in palette:
            palette[label] = '#ad8b42'
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), constrained_layout=True)
    for ax, frame, summary in zip(axes, frames, summaries):
        for label in labels:
            sub = frame[frame['copykat.pred'] == label]
            ax.scatter(sub.pixel_x, sub.pixel_y, s=14, c=palette[label], label=label, linewidths=0)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.set_title(f"{summary['section_id']}\n{summary['retained_spots']}/{summary['input_spots']} CNA-retained")
        ax.set_xlabel('Source image x (pixels)')
    axes[0].set_ylabel('Source image y (pixels)')
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='outside lower center', ncol=len(labels), frameon=False)
    fig.suptitle('P2 — official CopyKAT predictions; inferred labels, not spot-level DNA truth', fontsize=11)
    fig.savefig(destination/'P2_copykat_spatial_predictions.png', dpi=180)
    fig.savefig(destination/'P2_copykat_spatial_predictions.pdf')
    plt.close(fig)
    verification = dict(status='verified_completed', sections=summaries,
        method='unchanged official CopyKAT 1.2.5', dna_accuracy_evaluated=False,
        external_normal_labels_supplied=False, missing_spots_zero_imputed=False,
        signal_units='CopyKAT_native_centered_log_Freeman_Tukey_not_log2_ratio_or_integer_CN')
    write_json(destination/'verification.json', verification)
    lines = ['# P2 三张切片 CopyKAT 完成报告', '',
        '三张 P2 ST 切片均已在与 P6 相同的固定 CopyKAT 1.2.5 镜像中完成官方推理，相关容器退出码为 0，未触发 OOM。输入已转换为 P6 的稀疏 observation 契约，原始计数、所选计数与 MatrixMarket 读写一致。P2 未提供外部正常标注，采用官方自动基线，与 P6 rep1 的已知正常参考模式不同。', '',
        '| 切片 | 输入 spots | CNA 保留 spots | 输入基因 | CNA 保留基因 | 输出 bins | 耗时（分钟） |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for s in summaries:
        lines.append(f"| {s['section_id']} | {s['input_spots']} | {s['retained_spots']} | {s['input_genes']} | {s['retained_genes']} | {s['final_genomic_bins']} | {s['elapsed_seconds']/60:.2f} |")
    lines += ['', '## 原生预测标签', '', '这些是 CopyKAT 推断结果，不是独立肿瘤/正常真值，也不能由 aneuploid 标签直接推断 WGD。', '']
    for s in summaries:
        lines.append(f"- {s['section_id']}: " + ', '.join(f'{k}={v}' for k,v in s['label_counts'].items()))
    lines += ['', '## 核验与结果入口', '',
        '- 原始及最终 CNA 矩阵的值均为有限数；输出基因和 spot 可逆映射至输入，未将算法过滤项填为零。',
        '- 原生基因 profile 已独立复算，与所有保留组织 spots 的平均值一致；它不是肿瘤专属 profile。',
        '- `review/P2_all_sections.spot_predictions.tsv`：三切片逐 spot 预测、CNA 是否保留和坐标。',
        '- `review/P2_copykat_spatial_predictions.png` / `.pdf`：预测空间图。',
        '- `rep1/output`、`rep2/output`、`rep3/output`：官方原生 CNA、分类、热图、RDS 与描述性 profile。',
        '- `review/verification.json`：完整输出摘要、保留率、标签统计和校验记录。',
        '- `protocol.json`、`execution.json` 和 `container-terminal.json`：冻结参数、时间与容器终态。', '',
        '## 限制', '',
        'P2 为 ST-array，P6 为 Visium；同格式不意味着相同技术分辨率或信息条件。第二张组织选择表中的 21x1、23x1、25x1 缺少原始计数，未进入推理。P2 的 FACETS 参考已按 P6 接口保存，但仍有低纯度和大量零拷贝段的拟合疑点，本次未把它当作已验收 ground truth，也未报告 DNA 准确性分数。CopyKAT 输出为原生中心化 log Freeman–Tukey 信号，不能直接当成整数拷贝数或 log2 ratio。', '',
        '准备与复现说明见 `docs/P2_THREE_SECTIONS_20261007.md`。']
    notices = [(s['section_id'], n) for s in summaries for n in s['notices']]
    if notices:
        lines += ['', '## 日志提示', '']
        lines += [f'- {section}: `{notice}`' for section, notice in notices]
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps([{k:v for k,v in s.items() if k != 'output_files'} for s in summaries], indent=2), flush=True)


if __name__ == '__main__':
    main()
