"""Acquire the approved cohorts and export unchanged sparse supplied values."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from datasets.acquisition import provenance as cache
from datasets.catalog import NEW_DATASETS
from datasets.loading import load
from datasets.acquisition.prepare import prepare, prepare_matrix, pair_mapping

SOURCE = Path(__file__).parents[1] / 'cMD_downloads'
R = Path('/home/kapachy/.venvs/taxsea-r/bin/Rscript')
PARQUET_PYTHON = Path('/home/kapachy/miniforge3/envs/yamas_shotgun/bin/python')
DOWNLOADS = SOURCE / '.sources'
CMD_FILES = 'https://raw.githubusercontent.com/waldronlab/curatedMetagenomicData/afd13adf72a4cda3c60ce60e7d5f20ef04bd5f8e/inst/extdata/metadata.csv'
CMD_METADATA = 'https://raw.githubusercontent.com/waldronlab/curatedMetagenomicDataCuration/ffea85122e43c7c047451636f84dd823ba52c077/inst/extdata/sampleMetadata.csv'
HUB = 'https://mghp.osn.xsede.org/bir190004-bucket01/ExperimentHub/'
HF = 'https://huggingface.co/datasets/waldronlab/metagenomics_mac/resolve/781465e08de1bf565fb9c3b3a4bbcf1c9e13cb7e/'
PD_METADATA = 'https://raw.githubusercontent.com/ASAP-MAC/parkinsonsMetagenomicData/46cc48621cd88ed802b75b6209ce419c118399b6/data/sampleMetadata.rda'
# Source target column, negative/positive labels, and approved negative/positive counts.
COHORTS = {
    'YachidaS_2019': ('disease', 'healthy', 'CRC', 246, 258),
    'MetaCardis_2020_a': ('disease', 'healthy', 'T2D', 230, 537),
    'QinN_2014': ('study_condition', 'control', 'cirrhosis', 114, 123),
    'KarlssonFH_2013': ('study_condition', 'control', 'T2D', 43, 53),
    'NagySzakalD_2017': ('study_condition', 'control', 'ME/CFS', 50, 50),
    'FengQ_2015': ('study_condition', 'control', 'CRC', 61, 46),
    'YeZ_2018': ('study_condition', 'control', 'BD', 45, 20),
    'JoS_2022': ('control', 'Study Control', 'Case', 74, 82),
    'WallenZD_2022': ('control', 'Study Control', 'Case', 234, 490),
    'BoktorJC_2023': ('control', 'External Comparison Group', 'Case', 80, 92),
    'NishiwakiH_2024': ('control', 'Study Control', 'Case', 73, 94),
    'MetaCardis_2020_a_IHD': ('disease', 'MS', 'IHD', 357, 117),
    # Used in E23 only (POWER_COHORTS)
    'DuruIC_2024': ('control', 'Study Control', 'Case', 66, 68),
    'YuJ_2015': ('study_condition', 'control', 'CRC', 54, 74),
    'ZellerG_2014': ('study_condition', 'control', 'CRC', 61, 53),
    'VogtmannE_2016': ('study_condition', 'control', 'CRC', 52, 52),
}
# Cohorts taken from the ASAP-MAC species-stratified table
ASAP_MAC = ('JoS_2022', 'WallenZD_2022', 'BoktorJC_2023', 'NishiwakiH_2024', 'DuruIC_2024')
# MetaCardis cohorts: source disease value -> cohort label (other diseases are left out)
METACARDIS = {
    'MetaCardis_2020_a': {'healthy': 'healthy', 'T2D': 'T2D'},
    'MetaCardis_2020_a_IHD': {'MS': 'MS', 'CAD': 'IHD', 'HF;CAD': 'IHD'},
}
# Approved exclusions per cohort label: samples without any classified-pair abundance in the source table
EXCLUDED = {
    'MetaCardis_2020_a': {'T2D': 12, 'healthy': 4},
    'MetaCardis_2020_a_IHD': {'IHD': 5, 'MS': 8},
    # Boktor: 2 cases are not in the table; 11 samples have only unclassified gene families
    'BoktorJC_2023': {'Case': 3, 'External Comparison Group': 10},
}
TARGET_NOTES = {
    'QinN_2014': 'study_condition is authoritative; one detailed disease entry lists hepatitis only',
    'WallenZD_2022': 'one sample without a case/control label is left out',
    'BoktorJC_2023': 'controls are the population controls (External Comparison Group); household controls, '
                     'MSA and the Study Control rows (donor group BLANK) are left out',
    'MetaCardis_2020_a_IHD': 'IHD = disease CAD or HF;CAD (no T2D); controls = MS (metabolic syndrome without IHD '
                             'or T2D); same study as MetaCardis_2020_a, no shared samples',
    'VogtmannE_2016': 'six samples without study_condition (disease = healthy, no age or gender) are left out',
}
UNLABELLED = {'VogtmannE_2016': 6}  # samples without a target value, left out before the export


@lru_cache(None)
def conversion_versions():
    r = subprocess.check_output([str(R), '--version'], text=True, stderr=subprocess.STDOUT).splitlines()[0]
    arrow = subprocess.check_output([str(PARQUET_PYTHON), '-c',
        'import json,pyarrow,numpy,scipy;print(json.dumps(dict(pyarrow=pyarrow.__version__,numpy=numpy.__version__,scipy=scipy.__version__)))'], text=True)
    return dict(R=r, parquet=json.loads(arrow))


def download(url, path):
    """Resume interrupted transfers; validate completed downloads before reuse."""
    path = Path(path)
    receipt = path.with_name(path.name + '.download.json')
    if path.exists():
        saved = json.loads(receipt.read_text())
        if saved['url'] != url or saved['sha256'] != cache.file_hash(path):
            raise ValueError(f'Changed downloaded source: {path}')
        return saved
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.part')
    print(f'Downloading {url} -> {path}', flush=True)
    subprocess.run(['curl', '--fail', '--location', '--continue-at', '-', '--retry', '5',
        '--retry-all-errors', '--retry-delay', '5', '--connect-timeout', '30', '--silent', '--show-error',
        '--output', str(partial), url], check=True)
    saved = dict(url=url, sha256=cache.file_hash(partial), bytes=partial.stat().st_size)
    cache.write_json(receipt, saved)
    partial.replace(path)
    print(f'Download complete: {path.name}; {saved["bytes"]:,} bytes; sha256={saved["sha256"]}', flush=True)
    return saved


def read_sparse_rds(path, directory):
    extractor = Path(__file__).with_name('read_cmd.R')
    signature, record = cache.identity('rds_conversion', {'rds': cache.file_hash(path)}, {}, files=(extractor,))
    if not cache.complete(directory, signature):
        subprocess.run([str(R), str(extractor), str(path), str(directory)], check=True)
        cache.write_json(directory / 'protocol.json', record)
        cache.seal(directory, signature, [p for p in directory.iterdir() if p.is_file() and p.name != 'complete.json'])
    shape = tuple(map(int, (directory / 'shape.txt').read_text().split()))
    values = np.memmap(directory / 'x.bin', dtype='<f8', mode='r')
    rows = np.memmap(directory / 'i.bin', dtype='<i4', mode='r')
    if (directory / 'class.txt').read_text().strip() == 'dgCMatrix':
        pointers = np.memmap(directory / 'p.bin', dtype='<i4', mode='r')
        matrix = sparse.csc_matrix((values, rows, pointers), shape=shape)
    else:
        columns = np.memmap(directory / 'j.bin', dtype='<i4', mode='r')
        matrix = sparse.coo_matrix((values, (rows, columns)), shape=shape)
    return matrix, (directory / 'features.txt').read_text().splitlines(), (directory / 'samples.txt').read_text().splitlines()


def check_counts(samples, cohort):
    if samples.sample_id.duplicated().any() or samples.subject_id.isna().any() or samples.subject_id.duplicated().any():
        raise ValueError('Cohort must have unique samples and participants')
    expected = COHORTS[cohort][3:]
    actual = tuple(int((samples.y == y).sum()) for y in (0, 1))
    if actual != expected:
        raise ValueError(f'{cohort}: labels changed: expected {expected}, found {actual}')


def metacardis_source(directory, labels, expected_excluded):
    """Select MetaCardis samples by disease and apply the approved zero-classified exclusion.

    Args:
        directory: Folder with the local cMD MetaCardis_2020_a files.
        labels: Source disease value -> cohort label (e.g. CAD and HF;CAD -> IHD).
        expected_excluded: Approved number of samples without classified-pair abundance, per cohort label.

    Returns:
        matrix, features, sample IDs, metadata whose disease column holds the cohort label, omitted samples.
    """
    name = 'MetaCardis_2020_a'
    raw = mmread(directory / f'{name}_gene_families.mtx', spmatrix=True).tocsr()
    features = (directory / f'{name}_genes.txt').read_text().splitlines()
    ids = (directory / f'{name}_samples.txt').read_text().splitlines()
    metadata = pd.read_csv(directory / f'{name}_metadata.tsv', sep='\t', low_memory=False).set_index('sample_id').loc[ids]
    classified = np.fromiter(('|' in f and f.split('|', 1)[1] != 'unclassified' for f in features), dtype=bool)
    totals = np.asarray(raw[classified].sum(axis=0)).ravel()
    # Samples of the cohort's diseases; those without classified abundance must match the approved counts
    target = metadata.disease.isin(list(labels)).to_numpy()
    excluded = target & (totals == 0)
    omitted = metadata.iloc[np.flatnonzero(excluded)].reset_index()[['sample_id', 'disease']]
    observed = omitted.disease.map(labels).value_counts().to_dict()
    if observed != expected_excluded:
        raise ValueError(f'MetaCardis zero-classified sample counts changed: {observed}')
    keep = np.flatnonzero(target & ~excluded)
    selected = metadata.iloc[keep].reset_index()
    selected['disease'] = selected.disease.map(labels)
    print(f'MetaCardis: excluding {len(omitted)} approved zero-classified samples; keeping {len(keep)}.', flush=True)
    return raw[:, keep], features, [ids[i] for i in keep], selected, omitted


def prepare_one(name, metadata, resources):
    target, negative, positive, _, _ = COHORTS[name]
    folder = DOWNLOADS / name
    folder.mkdir(parents=True, exist_ok=True)
    if name == 'YachidaS_2019' or name in METACARDIS:
        directory = SOURCE / ('MetaCardis_2020_a' if name in METACARDIS else name)
        sources = {p.name: cache.file_hash(p) for p in directory.iterdir() if p.is_file()}
        kind = 'local_cmd'
    elif name in ASAP_MAC:
        sources = {
            filename: download(HF + filename, DOWNLOADS / filename)
            for filename in ('genefamilies_relab_stratified_uuid.parquet',)
        }
        sources['metadata'] = download(PD_METADATA, DOWNLOADS / 'parkinsons_sampleMetadata.rda')
        kind = 'parquet'
    else:
        selected = resources[resources.Title.astype(str).str.contains(name, regex=False)
                             & resources.Title.astype(str).str.contains('gene.families', case=False)].copy()
        if selected.empty:
            raise ValueError(f'No public gene-family resource for {name}')
        selected = selected.sort_values('RDataPath').iloc[-1]
        sources = {'rds': download(HUB + selected.RDataPath, folder / 'gene_families.rds'),
                   'metadata': cache.file_hash(DOWNLOADS / 'sampleMetadata.csv')}
        kind = 'rds'
    key, record = cache.identity('input_export', sources,
        dict(cohort=name, target_column=target, negative=negative, positive=positive,
             expected_counts=COHORTS[name][3:], normalization='none', transformation='none',
             source_units='relative abundance; preserved as supplied', conversion_software=conversion_versions(),
             **(dict(exclusion='no classified-pair abundance in the source table (rule approved 2026-10-28)',
                     excluded_negative=EXCLUDED[name].get(negative, 0),
                     excluded_positive=EXCLUDED[name].get(positive, 0)) if name in EXCLUDED else {}),
             target_note=TARGET_NOTES.get(name, '')),
        (prepare, prepare_matrix, pair_mapping, check_counts)
        + ((read_sparse_rds,) if kind == 'rds' else ())
        + ((metacardis_source,) if name in METACARDIS else ()),
        files=((Path(__file__).with_name('read_cmd.R'),) if kind == 'rds' else
               (Path(__file__).with_name('read_parquet.py'),) if kind == 'parquet' else ()),
        software=('numpy', 'scipy', 'pandas'))
    destination = cache.CACHE / 'inputs' / name
    if destination.exists():
        saved = json.loads((destination / 'protocol.json').read_text())
        if saved != record:
            raise ValueError(f'Existing input export is incompatible: {destination}')
        if not cache.complete(destination, key):
            raise ValueError(f'Incomplete input export: {destination}')
        check_counts(pd.read_csv(destination / 'samples.csv'), name)
        print(f'{name}: compatible input export already complete', flush=True)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.import_', dir=destination.parent) as temporary:
        output = Path(temporary) / name
        if name in METACARDIS:
            matrix, features, ids, source_metadata, omitted = metacardis_source(directory, METACARDIS[name], EXCLUDED[name])
            prepare_matrix(name, matrix, features, ids, source_metadata, source_study='MetaCardis_2020_a',
                target_column=target, negative_label=negative, positive_label=positive, destination=output)
            omitted.to_csv(output / 'excluded_samples.csv', index=False)
        elif kind == 'local_cmd':
            prepare(name, directory, name, target_column=target, negative_label=negative,
                    positive_label=positive, destination=output)
        elif kind == 'rds':
            matrix, features, ids = read_sparse_rds(folder / 'gene_families.rds', folder / 'slots')
            study = metadata[metadata.study_name.eq(name)]
            if name in UNLABELLED:
                unlabelled = study[study.sample_id.isin(ids) & study[target].isna()]
                if len(unlabelled) != UNLABELLED[name]:
                    raise ValueError(f'{name}: samples without a label changed: {len(unlabelled)}')
                labelled = ~np.isin(ids, unlabelled.sample_id)
                matrix, ids = matrix.tocsc()[:, labelled], np.array(ids)[labelled].tolist()
            prepare_matrix(name, matrix, features, ids, study.copy(),
                source_study=name, target_column=target, negative_label=negative,
                positive_label=positive, destination=output)
            if name in UNLABELLED:
                unlabelled.to_csv(output / 'excluded_samples.csv', index=False)
        else:
            # Labelled samples of this study, then their values from the stratified table
            subprocess.run([str(R), '-e',
                'args<-commandArgs(TRUE);e<-new.env();load(args[1],e);'
                'x<-as.data.frame(e$sampleMetadata);x<-x[x$study_name==args[3]&x$control%in%args[4:5]&!is.na(x$uuid),];'
                'write.csv(x[,intersect(c("sample_id","subject_id","uuid","control","BioSample","NCBI_accession"),names(x))],args[2],row.names=FALSE)',
                str(DOWNLOADS / 'parkinsons_sampleMetadata.rda'), str(folder / 'metadata.csv'),
                name, negative, positive], check=True)
            subprocess.run([str(PARQUET_PYTHON), str(Path(__file__).with_name('read_parquet.py')),
                str(DOWNLOADS / 'genefamilies_relab_stratified_uuid.parquet'),
                str(folder / 'metadata.csv'), str(folder)], check=True)
            matrix = sparse.load_npz(folder / 'values.npz')
            samples = pd.read_csv(folder / 'metadata.csv', dtype=str)
            # Samples with no classified pair in the table must match the approved exclusion
            absent = samples.uuid.isin((folder / 'absent.txt').read_text().split()).to_numpy()
            observed = samples.control[absent].value_counts().to_dict()
            if observed != EXCLUDED.get(name, {}):
                raise ValueError(f'{name}: samples without classified pairs changed: {observed}')
            prepare_matrix(name, matrix[:, ~absent], (folder / 'features.txt').read_text().splitlines(),
                samples.sample_id[~absent].tolist(), samples[~absent], source_study=name, target_column=target,
                negative_label=negative, positive_label=positive, destination=output)
            samples[absent].to_csv(output / 'excluded_samples.csv', index=False)
        samples = pd.read_csv(output / 'samples.csv')
        check_counts(samples, name)
        cache.write_json(output / 'protocol.json', record)
        cache.seal(output, key, [p for p in output.iterdir() if p.is_file()])
        output.replace(destination)
    data = load(name)
    print(f'{name}: READY samples={len(data.y)}, pairs={data.X.shape[1]}, '
          f'genes={len(np.unique(data.feature_axes[:, 1]))}, bacteria={len(np.unique(data.feature_axes[:, 0]))}', flush=True)


def prepare_all(names=NEW_DATASETS):
    """Acquire and export the named cohorts, then audit shared accessions across all exports."""
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    download(CMD_METADATA, DOWNLOADS / 'sampleMetadata.csv')
    download(CMD_FILES, DOWNLOADS / 'resources.csv')
    metadata = pd.read_csv(DOWNLOADS / 'sampleMetadata.csv', low_memory=False)
    resources = pd.read_csv(DOWNLOADS / 'resources.csv')
    failures = []
    for name in names:
        print(f'{name}: acquiring/preparing approved cohort', flush=True)
        cache.write_json(DOWNLOADS / 'status.json', dict(dataset=name, stage='preparing'))
        try:
            prepare_one(name, metadata, resources)
        except Exception as error:
            import traceback
            traceback.print_exc()
            failures.append(dict(dataset=name, error=f'{type(error).__name__}: {error}'))
            pd.DataFrame(failures).to_csv(DOWNLOADS / 'failures.csv', index=False)
    if not failures:
        (DOWNLOADS / 'failures.csv').unlink(missing_ok=True)
    audit_overlap(metadata)
    cache.write_json(DOWNLOADS / 'status.json', dict(dataset=None, stage='incomplete' if failures else 'complete'))
    return failures


def audit_overlap(metadata):
    """Record shared sequencing accessions; cohorts are evaluated separately, never pooled."""
    records = []
    for directory in (cache.CACHE / 'inputs').iterdir():
        if not (directory / 'samples.csv').exists():
            continue
        samples = pd.read_csv(directory / 'samples.csv', dtype=str)
        if directory.name in ASAP_MAC:
            source = pd.read_csv(DOWNLOADS / directory.name / 'metadata.csv', dtype=str)
        elif directory.name in METACARDIS:
            source = metadata.loc[metadata.study_name.eq('MetaCardis_2020_a')]
        else:
            source = metadata.loc[metadata.study_name.eq(directory.name.removesuffix('_unique'))]
        source = source.loc[source.sample_id.isin(samples.sample_id)]
        for _, row in source.iterrows():
            tokens = {str(row.sample_id)}
            for field in ('NCBI_accession', 'BioSample'):
                if field in row and pd.notna(row[field]):
                    tokens.update(str(row[field]).replace(',', ';').split(';'))
            for token in tokens:
                token = token.strip()
                if token.startswith(('SAMN', 'SAMEA', 'SAMD', 'SRR', 'ERR', 'DRR')):
                    records.append(dict(dataset=directory.name, sample_id=row.sample_id, accession=token))
    frame = pd.DataFrame(records, columns=['dataset', 'sample_id', 'accession']).drop_duplicates()
    shared = frame.groupby('accession').dataset.transform('nunique') > 1
    overlap = frame.loc[shared].sort_values(['accession', 'dataset'])
    overlap.to_csv(DOWNLOADS / 'cohort_overlap.csv', index=False)
    print(f'Cross-cohort accession audit: {overlap.accession.nunique()} shared accessions; cohorts remain separate.', flush=True)


if __name__ == '__main__':
    # Cohort names on the command line, or the eight cohorts of 2026-10-28
    prepare_all(sys.argv[1:] or NEW_DATASETS)
