"""Build a portable allowlisted P2 input and provisional DNA-reference archive."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import anndata as ad
import numpy as np
import pandas as pd
from scipy import io, sparse
from bioalgo.observations import ObservationReader
from bioalgo.real_benchmark import checked_facets_truth
from bioalgo.util import sha256, write_json


def read(path):
    return json.loads(path.read_text())


def equal_sparse(left, right):
    assert left.shape == right.shape and (left.tocsr() != right.tocsr()).nnz == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-directory', type=Path, required=True)
    args = parser.parse_args()
    folder = args.output_directory.resolve()
    archive = folder.with_suffix('.zip')
    assert not folder.exists() and not archive.exists(), 'Fresh output paths required'
    folder.mkdir(parents=True)
    run = ROOT / 'runs/copykat-p2-20261007-a4'
    all_sections, verification, provenance = [], [], []
    for rep in (1, 2, 3):
        sid = f'P2_ST_rep{rep}'
        original = ROOT / f'data/st_cnabench/observations/{sid}_full'
        protocol = read(run / f'rep{rep}/protocol.json')
        source_manifest = read(original / 'manifest.json')
        assert sha256(original / 'manifest.json') == protocol['observation_sha256']
        dest = folder / 'inputs' / sid
        dest.mkdir(parents=True)
        with ObservationReader(original / 'manifest.json') as reader:
            counts = reader.read_counts(0, reader.shape[0]).astype(np.int64)
            axes = reader.axes
            genes, spots = axes['gene_ids'].astype(str), axes['spot_ids'].astype(str)
            coordinates = axes['coordinates'].copy()
            assert not axes['reference_mask'].any()
        source_input = run / f'rep{rep}/input'
        for name in ('counts.mtx', 'genes.txt', 'spots.txt', 'gene_mapping.tsv'):
            assert sha256(source_input / name) == protocol['input_files'][name]
        assert genes.tolist() == (source_input / 'genes.txt').read_text().splitlines()
        assert spots.tolist() == (source_input / 'spots.txt').read_text().splitlines()
        equal_sparse(io.mmread(source_input / 'counts.mtx').T, counts)
        mapping = pd.read_csv(source_input / 'gene_mapping.tsv', sep='\t', dtype={'chromosome': str})
        mapping = mapping.set_index('gene_id').loc[genes]
        features = pd.DataFrame({'gene_id': genes, 'gene_symbol': mapping.symbol.to_numpy(),
                                 'chromosome': axes['chromosomes'].astype(str),
                                 'start_0based': axes['starts'], 'end_exclusive': axes['ends']})
        assert features.gene_id.is_unique and (features.end_exclusive > features.start_0based).all()
        features.to_csv(dest / 'features.tsv', sep='\t', index=False)
        (dest / 'barcodes.tsv').write_text('\n'.join(spots) + '\n')
        with (source_input / 'counts.mtx').open('rb') as src, (dest / 'counts.mtx.gz').open('wb') as target:
            with gzip.GzipFile(fileobj=target, mode='wb', filename='', mtime=0) as compressed:
                shutil.copyfileobj(src, compressed)
        spatial = pd.read_csv(original / 'source_spot_coordinates.tsv', sep='\t').set_index('spot_id').loc[spots].reset_index()
        assert np.allclose(spatial[['pixel_x', 'pixel_y']], coordinates, rtol=0, atol=1e-8)
        spatial.insert(0, 'section_id', sid)
        spatial.to_csv(dest / 'spatial.tsv', sep='\t', index=False)
        image_src = original / 'tissue_image.jpg'
        shutil.copyfile(image_src, dest / 'tissue_image.jpg')
        assert sha256(image_src) == sha256(dest / 'tissue_image.jpg')
        obs = spatial.set_index('spot_id')
        obs['patient_id'] = 'P2'
        obs['reference_status'] = 'unknown'
        var = features.set_index('gene_id')
        obj = ad.AnnData(X=counts, obs=obs, var=var)
        obj.obsm['spatial'] = coordinates
        obj.uns['dataset_description'] = 'Prepared integer counts supplied to CopyKAT, before algorithm filtering'
        obj.uns['genome_build'] = 'GRCh38'
        obj.uns['gene_interval_convention'] = '0-based-half-open'
        obj.uns['coordinate_units'] = 'source_full_resolution_image_pixels'
        obj.uns['tissue_image_relative_to_h5ad'] = 'tissue_image.jpg'
        obj.uns['normal_reference_available'] = False
        obj.write_h5ad(dest / 'counts.h5ad', compression='gzip')
        restored = ad.read_h5ad(dest / 'counts.h5ad')
        equal_sparse(restored.X, counts)
        assert restored.obs_names.tolist() == spots.tolist() and restored.var_names.tolist() == genes.tolist()
        assert np.array_equal(restored.obsm['spatial'], coordinates)
        with gzip.open(dest / 'counts.mtx.gz', 'rb') as stream:
            equal_sparse(io.mmread(stream).T, counts)
        with gzip.open(dest / 'counts.mtx.gz', 'rb') as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
                digest.update(chunk)
            assert digest.hexdigest() == protocol['input_files']['counts.mtx']
        exclusions = pd.read_csv(original / 'selected_spots_without_counts.tsv', sep='\t')
        exclusions.to_csv(dest / 'excluded_selected_spots_without_counts.tsv', sep='\t', index=False)
        accession = f'GSM{4284315 + rep}'
        section = {'section_id': sid, 'patient_id': 'P2', 'GEO_accession': accession,
                   'spots': len(spots), 'genes': len(genes), 'total_counts': int(counts.sum()),
                   'files': {'h5ad': 'counts.h5ad', 'matrix_market': 'counts.mtx.gz', 'features': 'features.tsv',
                             'barcodes': 'barcodes.tsv', 'spatial': 'spatial.tsv', 'image': 'tissue_image.jpg',
                             'excluded_spots': 'excluded_selected_spots_without_counts.tsv'},
                   'h5ad_orientation': 'spots_by_genes', 'matrix_market_orientation': 'genes_by_spots',
                   'normal_or_tumor_labels': 'not_available', 'genome_build': 'GRCh38',
                   'gene_intervals': '0-based-half-open', 'spatial_units': 'full-resolution image pixels',
                   'counts_state': 'integer, not normalized; before CopyKAT filtering',
                   'image_size': read(original / 'preparation.json')['source_image_size'],
                   'excluded_selected_spots_without_counts': exclusions.spot_id.tolist()}
        write_json(dest / 'manifest.json', section)
        all_sections.append({'section_id': sid, 'manifest': f'inputs/{sid}/manifest.json',
                             'spots': len(spots), 'genes': len(genes), 'GEO_accession': accession})
        provenance.append({'section_id': sid, 'source_observation_manifest_sha256': protocol['observation_sha256'],
                           'original_method_input_counts_mtx_sha256': protocol['input_files']['counts.mtx'],
                           'source_gene_mapping_sha256': protocol['input_files']['gene_mapping.tsv'],
                           'gene_annotation_sha256': source_manifest['annotation_sha256'],
                           'gene_annotation_commit': source_manifest['annotation_commit'],
                           'source_files': [{'name': Path(v['name']).name, 'sha256': v['sha256']}
                                            for k, v in source_manifest['source_files'].items() if k != 'acquisition_receipt'],
                           'preparation': {'selection': source_manifest['selection'],
                                           'gene_decisions': read(original / 'preparation.json')['gene_decisions']}})
        verification.append({'section_id': sid, 'matrix_market_equals_original_copykat_input': True,
                              'h5ad_counts_axes_coordinates_roundtrip': True,
                              'original_observation_count_hash_verified': True,
                              'shape': list(counts.shape), 'total_counts': int(counts.sum())})
        print(f'{sid}: inputs and portable formats verified', flush=True)
    gt_src = ROOT / 'data/st_cnabench/truth/P2_facets'
    tm, vcf = checked_facets_truth(gt_src / 'P2_ST_rep1_full.truth.json', require_minor=False)
    gt = folder / 'ground_truth'
    gt.mkdir()
    compressed_vcf = gt_src / 'P2_tumor_vs_P2_normal.vcf.gz'
    assert gzip.decompress(compressed_vcf.read_bytes()) == vcf.read_bytes()
    shutil.copyfile(compressed_vcf, gt / compressed_vcf.name)
    shutil.copyfile(gt_src / 'segments.tsv', gt / 'segments.tsv')
    plot = Path('/mnt/d/cscc_facets_work/facets/P2/cval150_seed20261005/P2_tumor_vs_P2_normal.cnv.png')
    shutil.copyfile(plot, gt / 'FACETS_diagnostic.png')
    segment_frame = pd.read_csv(gt / 'segments.tsv', sep='\t')
    assert len(segment_frame) == 258 and (segment_frame.total_copy == 0).sum() == 123
    gt_metadata = {'patient_id': 'P2', 'shared_by_sections': [x['section_id'] for x in all_sections],
                   'genome_build': 'GRCh38', 'coordinate_convention': '1-based-inclusive',
                   'files': {'vcf_gz': compressed_vcf.name, 'segments': 'segments.tsv', 'diagnostic_plot': 'FACETS_diagnostic.png'},
                   'vcf_uncompressed_sha256': sha256(vcf), 'vcf_gz_sha256': sha256(compressed_vcf),
                   'source': 'Matched tumor/normal bulk WES, locally reconstructed FACETS reference',
                   'tumor_run': 'SRR11870469', 'normal_run': 'SRR11870470', 'FACETS_version': '0.6.2',
                   'cval': [25, 150], 'random_seed': 20261005,
                   'purity': 0.275519654204733, 'ploidy': 1.43931759270365, 'total_segments': 258,
                   'zero_copy_segments': 123, 'missing_minor_copy_segments': 20,
                   'scientific_status': tm['scientific_status'], 'limitations': tm['limitations'],
                   'spot_level_truth_available': False, 'WGD_truth_available': False}
    write_json(gt / 'manifest.json', gt_metadata)
    write_json(folder / 'dataset.json', {'name': 'P2_method_inputs_and_ground_truth', 'patient_id': 'P2',
        'independent_patients': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'sections': all_sections, 'ground_truth_manifest': 'ground_truth/manifest.json',
        'selection': 'Only prepared method inputs and shared provisional DNA reference; no method predictions',
        'note': 'All paths are relative to this package or the containing section manifest.'})
    write_json(folder / 'provenance.json', {'packaging_script_sha256': sha256(Path(__file__)),
                                          'RNA_sections': provenance,
                                          'DNA_uncompressed_vcf_sha256': sha256(vcf)})
    write_json(folder / 'VALIDATION.json', {'status': 'passed', 'sections': verification,
                                          'DNA_vcf_lossless': True, 'DNA_segments': 258,
                                          'no_fastq_bam_or_algorithm_predictions': True})
    (folder / 'README.md').write_text(README, encoding='utf-8')
    all_files = sorted(p for p in folder.rglob('*') if p.is_file())
    assert len(all_files) == 32, len(all_files)
    for path in all_files:
        assert path.resolve().is_relative_to(folder) and not path.is_symlink()
        assert not any(s in path.name.lower() for s in ('fastq', '.bam', '.bai', '.cram', 'prediction'))
    hashes = {str(p.relative_to(folder)): sha256(p) for p in all_files}
    (folder / 'SHA256SUMS.txt').write_text(''.join(f'{digest}  {name}\n' for name, digest in hashes.items()))
    with zipfile.ZipFile(archive, mode='x', compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        for path in sorted(p for p in folder.rglob('*') if p.is_file()):
            z.write(path, str(Path(folder.name) / path.relative_to(folder)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        expected = {str(Path(folder.name) / p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()}
        assert set(z.namelist()) == expected
        for name, digest in hashes.items():
            assert hashlib.sha256(z.read(str(Path(folder.name) / name))).hexdigest() == digest
        assert z.read(str(Path(folder.name) / 'SHA256SUMS.txt')) == (folder / 'SHA256SUMS.txt').read_bytes()
    archive_sha = sha256(archive)
    archive.with_suffix('.zip.sha256').write_text(f'{archive_sha}  {archive.name}\n')
    write_json(folder.parent / (folder.name + '.packaging_verification.json'),
               {'status': 'verified', 'archive': archive.name, 'bytes': archive.stat().st_size,
                'sha256': archive_sha, 'archive_crc_verified': True, 'all_member_hashes_verified': True,
                'files': len(expected), 'sections': all_sections})
    print(json.dumps({'archive': str(archive), 'bytes': archive.stat().st_size, 'files': len(expected), 'sha256': archive_sha}), flush=True)


README = '''# P2 方法输入与配套 DNA CNA 参考

此包包含一个 cSCC 患者 P2 的三张 ST-array 切片，及三张切片共用的一份配对 bulk WES FACETS 参考。可以直接解压使用，无需原项目、原机器路径或专用 benchmark 读取器。

**ground_truth/ 是暂定 DNA 参考，不是已经验收的高置信真值。** FACETS 估计纯度 27.55%、倍性 1.439，258 段中 123 段总拷贝数为 0，需复核拟合。没有逐 spot 肿瘤/正常真值、克隆真值或 WGD 真值。DNA 仅供评测，不应作为 RNA-only 方法的推理输入。

## 内容

| 切片 | GEO | spots | genes |
|---|---|---:|---:|
| P2_ST_rep1 | GSM4284316 | 666 | 15179 |
| P2_ST_rep2 | GSM4284317 | 646 | 15331 |
| P2_ST_rep3 | GSM4284318 | 638 | 15580 |

每个 `inputs/P2_ST_repN/` 包含：

- `counts.h5ad`：稀疏整数计数，**spots × genes**；行名原始 spot ID，列名 Ensembl gene ID；`obsm['spatial']` 是原始全分辨率图像坐标，`obs`/`var` 提供相应元数据。
- `counts.mtx.gz`：相同计数的 Matrix Market，**genes × spots**，可直接用于 CopyKAT。与本次实际喂给 CopyKAT 的矩阵解压后逐字节一致。
- `features.tsv`：有表头，行顺序对应 MTX 基因轴，含 Ensembl ID、symbol、染色体及基因区间；它不是无表头的标准 10x features 文件。
- `barcodes.tsv`：无表头，每行一个 spot ID，顺序对应 MTX spot 轴。
- `spatial.tsv`：有表头，按矩阵 spot 顺序排列；`x,y` 是原网格坐标，`new_x,new_y` 为原选择表数值，`pixel_x,pixel_y` 为图像坐标。
- `tissue_image.jpg`：原始全分辨率组织图；包内未缩放、未构造新的配准变换。绘制图像时使用左上角为原点、向下增加的像素 y 轴。
- `excluded_selected_spots_without_counts.tsv`：原选择表中缺少计数的 spots；rep2 的 21x1、23x1、25x1 被明确排除，没有补零。
- `manifest.json`：维度、单位、相对路径和说明。

`ground_truth/` 包含原生 `P2_tumor_vs_P2_normal.vcf.gz`、易读 `segments.tsv`、FACETS 诊断图和说明清单。VCF 原文保留，头部历史路径仅为来源信息，不是运行依赖。`TCN_EM` 是总拷贝数，`LCN_EM` 是 minor 拷贝数；20 个 minor 值缺失仍为未知，不能填作正常状态。segments 表用 `.` 表示缺失。

## 读取示例

Python / Scanpy（在解压后的包目录运行）：

```python
import anndata as ad
adata = ad.read_h5ad('inputs/P2_ST_rep1/counts.h5ad')
counts_spots_by_genes = adata.X  # 未归一化的整数计数
gene_ids = adata.var_names
spot_ids = adata.obs_names
coordinates = adata.obsm['spatial']
```

R / CopyKAT（在包目录运行）：

```r
library(Matrix)
p <- 'inputs/P2_ST_rep1'
con <- gzfile(file.path(p, 'counts.mtx.gz'), 'rt')
x <- readMM(con)
close(con)
genes <- read.delim(file.path(p, 'features.tsv'), stringsAsFactors=FALSE)
spots <- readLines(file.path(p, 'barcodes.tsv'))
rownames(x) <- genes$gene_id
colnames(x) <- spots
# x 为 genes × spots；Ensembl ID 在 CopyKAT 中使用 id.type='E'
# 没有已提供的正常参考标签，需显式按所用方法的 reference-free 模式处理。
```

两个计数文件是同一份数据的替代格式，不要把它们当成不同样本。H5AD 的 `reference_status=unknown` 既不是正常，也不是肿瘤标签。合并切片时须用 section_id + spot_id 区分重名 spots。

## 准备和坐标约定

- 包含完整的**本次方法输入**，在 CopyKAT 的内部过滤之前；没有按 CopyKAT 最终保留结果裁剪输入。
- 使用原组织选择表，保留有计数的选中 spots；基因通过固定注释的精确且唯一 symbol→Ensembl 映射，保留常染色体及所选组织中非零表达基因。未作表达归一化、对数变换或批次混合。
- 本包不是全部原始 RNA 特征/网格点的备份；未映射基因、性染色体和所选组织中全零基因不在当前方法输入中。各类排除数量见 `provenance.json`。
- 基因坐标为 GRCh38、0-based half-open；VCF 与 segments 表坐标为 1-based inclusive。自行对齐时必须显式处理此差异。
- 三张切片共用同一患者 DNA 参考；不是三份独立 DNA，也不代表相同细胞或完全相同组织区域。
- 参考的 WES run：肿瘤 SRR11870469、正常 SRR11870470。原始计数和图像的来源文件名/哈希见 `provenance.json`。

## 校验与边界

`SHA256SUMS.txt` 覆盖包内除自身外的全部文件；Linux/macOS 可在包目录运行 `sha256sum -c SHA256SUMS.txt`。`VALIDATION.json` 记录矩阵与原方法输入一致、H5AD 回读及坐标核验结果。

本包不包含 FASTQ、BAM/CRAM、pileup、大型参考基因组、其他患者数据、benchmark 环境、模型预测/评分结果或运行日志。两个计数格式为兼容不同方法而保留；组织图供使用空间或形态信息的方法使用。
'''


if __name__ == '__main__':
    main()
