"""Actual validation worker -> inherited T0 -> selection, using tiny synthetic data.

The isolated workspace changes only model/data sizes, frozen update-count
assertions and CUDA availability/memory probes. Training, MAS consolidation,
checkpointing, dev inference, import_t0 and artifact publication execute for real.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def worker_smoke(destination, *, pipeline=False):
    import hashlib
    import numpy as np
    import pandas as pd
    import torch
    from unittest.mock import Mock, patch

    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    package = ROOT / 'experiments/adaptation_and_robustness'
    work = destination / 'work'
    command = [sys.executable, '-B', str(package/'tools/configure.py'), '--work', str(work)]
    for key in ('data', 'cache', 'weights', 'mimic', 'ctrate'):
        command += ['--'+key, str(destination/key)]
    subprocess.run(command, check=True, stdout=subprocess.PIPE)
    runtime_files = {str(path.relative_to(work/'validation/code/src')): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in (work/'validation/code/src').rglob('*.py')}
    cache = destination / 'cache'
    cache.mkdir()
    image_size, volume_size = (224, 112) if pipeline else (8, 8)
    patch2d, patch3d = (32, 16) if pipeline else (4, 4)
    manifests = work / 'new_methods/protocols/ordinary4/manifests'
    manifests.mkdir()
    protocol_path = manifests.parent/'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    classes = protocol['global_classes']
    shared = {'Lung Opacity', 'Cardiomegaly', 'Atelectasis', 'Pleural Effusion', 'Consolidation'}
    hashes = {}
    for name in protocol['data_binding']['manifest_sha256']:
        source = 'native_2d' if name.startswith('mimic') else 'native_3d'
        split = 'test' if name.endswith('test') else name.rsplit('_', 1)[1]
        stage = 'T3' if split == 'test' else name.split('_')[1].upper()
        introduced = next(x for x in protocol['stages'] if x['name'] == stage)['supervised_classes_by_source'][source]
        observed = shared if source == 'native_2d' else set(classes)
        rows = []
        for i in range(2):
            pixel = cache/f'{source}_{i}.npy'
            if not pixel.exists():
                array = np.full((image_size, image_size) if source == 'native_2d' else (volume_size,)*3,
                                30+i*150 if source == 'native_2d' else -1+i*2,
                                dtype=np.uint8 if source == 'native_2d' else np.int16)
                np.save(pixel, array)
            identity = f'{split}_{i}'
            mask = ''.join('1' if c in observed else '0' for c in classes)
            rows.append(dict(patient_id='patient_'+identity, study_id='study_'+identity if source == 'native_2d' else '',
                dicom_id='dicom_'+identity if source == 'native_2d' else '', scan_id='scan_'+identity if source == 'native_3d' else '',
                reconstruction_id='recon_'+identity if source == 'native_3d' else '', raw_path='synthetic-unused',
                processed_path=str(pixel), processed_checksum=hashlib.sha256(pixel.read_bytes()).hexdigest(),
                global_target_vector=''.join(str(i) if c in observed else '0' for c in classes),
                source_valid_label_mask=mask, train_supervision_mask=''.join('1' if c in introduced else '0' for c in classes),
                exclusion_reason='', stage_id=stage, benchmark_split=split, selected_view='AP', qc_status='ok'))
        path = manifests/(name+'.parquet')
        pd.DataFrame(rows).to_parquet(path, index=False)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    protocol['data_binding']['manifest_sha256'] = hashes
    protocol_path.write_text(json.dumps(protocol))
    for run in ('D_s2027_T0', 'D_s2027_L1p0'):
        path = work/f'validation/configs/{run}.json'
        conf = json.loads(path.read_text())
        conf['run']['device'] = 'cpu'
        conf['run']['batch_size'] = dict(native_2d=2, native_3d=2)
        model = conf['run']['model_config']
        model['encoder'].update(embed_dim=4, depth=1, num_heads=1, mlp_ratio=2)
        model['tokenizer_2d'].update(image_size=[image_size]*2, patch_size=[patch2d]*2, embed_dim=4)
        model['tokenizer_3d'].update(volume_size=[volume_size]*3, patch_size=[patch3d]*3, embed_dim=4)
        conf['data'].update(image_cache_dir=str(cache), volume_cache_dir=str(cache), image_size=image_size, volume_shape=[volume_size]*3, eval_batch_size=2)
        conf['_initialization'] = {'mode':'scratch'}
        path.write_text(json.dumps(conf))
    worker_path = work/'validation/scripts/worker.py'
    original = worker_path.read_text()
    narrowed = original.replace('9050', '10').replace('18120', '30').replace('905', '1').replace('604', '1')
    worker_path.write_text(narrowed)
    subprocess.run([sys.executable, '-B', str(package/'tools/freeze.py'), '--work', str(work), '--family', 'validation'], check=True, stdout=subprocess.PIPE)
    sys.path.insert(0, str(work/'validation/scripts'))
    import worker
    worker.COUNTS = {stage:[2,2] for stage in worker.STAGES}
    os.environ['CUDA_VISIBLE_DEVICES'] = 'synthetic-cpu-probe'
    # Limit CUDA simulation to the worker's guard and memory reporting.
    cuda_probe = Mock(spec=torch.cuda)
    cuda_probe.is_available.return_value = True
    cuda_probe.device_count.return_value = 1
    cuda_probe.max_memory_allocated.return_value = 0
    cuda_probe.max_memory_reserved.return_value = 0
    with patch.object(worker, 'torch', Mock(wraps=torch, cuda=cuda_probe)):
        worker.train('D_s2027_T0')
        worker.train('D_s2027_L1p0')
        root = work/'validation/outputs/D_s2027_L1p0'
        manifest = json.loads((root/'run_manifest.json').read_text())
        assert [r['stage'] for r in manifest['stages']] == worker.STAGES
        assert manifest['optimizer_steps_represented'] == 40
        assert manifest['optimizer_steps_excluding_inherited'] == 30
        assert manifest['stages'][0]['optimizer_steps_this_process'] == 0
        assert manifest['stages'][0]['inherited_stage']['source_run_id'] == 'D_s2027_T0'
        assert sum(r['optimizer_steps_this_process'] for r in manifest['stages'][1:]) == 30
        # Old completed runs lack precisely these two artifacts. Reconcile them
        # via the actual public train entry without new updates or inference.
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for folder in ('checkpoints','metrics','predictions') for p in (root/folder).glob('*')}
        (root/'run_manifest.json').unlink()
        (root/'reports/stage_T0.json').unlink()
        with patch.object(worker.Runner, 'run_stage', side_effect=AssertionError('completed repair must not train')):
            worker.train('D_s2027_L1p0')
        assert json.loads((root/'run_manifest.json').read_text())['stage_anchors'] == manifest['stage_anchors']
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p,h in before.items())
        # Repeated completion checks preserve manifest bytes for selection locks.
        digest = hashlib.sha256((root/'run_manifest.json').read_bytes()).hexdigest()
        worker.train('D_s2027_L1p0')
        assert hashlib.sha256((root/'run_manifest.json').read_bytes()).hexdigest() == digest
        # A source report copied from the wrong tensor state must be rejected.
        source_report = work/'validation/outputs/D_s2027_T0/reports/stage_T0.json'
        previous = source_report.read_bytes()
        bad = json.loads(previous); bad['canonical_model_state_sha256'] = '0'*64
        source_report.write_text(json.dumps(bad))
        try:
            try:
                worker.train('D_s2027_L1p0')
                raise AssertionError('changed inherited source must fail')
            except ValueError as exc:
                assert 'source report disagrees' in str(exc)
        finally:
            source_report.write_bytes(previous)
    runs = {'schema_version':1,'partition':'internal_development',
        'conditions':[{'name':'synthetic-validation','config_keys':['L1p0'],'seeds':[2027],'epsilon':1.0}],
        'runs':[{'run_id':'D_s2027_L1p0','config_key':'L1p0','seed':2027,
                 'plan':str(work/'validation/configs/D_s2027_L1p0.json'),'run_directory':str(root),
                 'code_path':str(work/'validation/code/src'),'candidate_sets':['synthetic-validation']}]}
    runs_path = destination/'runs.json'; runs_path.write_text(json.dumps(runs))
    selected = destination/'selection'
    proc = subprocess.run([sys.executable, '-B', str(ROOT/'scripts/prepare_selection.py'), '--runs', str(runs_path),
                           '--output', str(selected), '--external-condition', 'synthetic-validation'], check=True, capture_output=True, text=True)
    summary = {'work':str(work),'run':str(root),'runs':str(runs_path),'selection':str(selected),
        'actual_optimizer_updates':40,'inherited_T0_updates':10,'new_continuation_updates':30,
        'selection_result':json.loads(proc.stdout),'completed_run_repair_without_training':True,
        'pipeline_input_shapes':{'image_size':image_size,'volume_size':volume_size},
        'repeated_completion_preserves_manifest':True,'changed_source_report_rejected':True,
        'boundaries':['tiny synthetic pixels/manifests and model; original four-stage class order',
                      'temporary worker budget assertions 905/604 steps per epoch -> 1, still 10 real epochs',
                      'CUDA availability/device count and memory accounting only; actual model and optimizer on CPU'],
        'runtime_source_files_modified':any(hashlib.sha256((work/'validation/code/src'/relative).read_bytes()).hexdigest() != digest
                                            for relative,digest in runtime_files.items())}
    assert not summary['runtime_source_files_modified']
    (destination/'verification.json').write_text(json.dumps(summary, indent=2))
    return summary


class ValidationArtifactsTests(unittest.TestCase):
    def test_actual_worker_completed_repair_and_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            proc = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--worker-smoke', directory],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout[-3000:]+'\n'+proc.stderr)
            result = json.loads((Path(directory)/'verification.json').read_text())
            self.assertEqual(result['actual_optimizer_updates'], 40)
            self.assertEqual(result['selection_result']['candidate_runs'], 1)
            self.assertEqual(result['selection_result']['paired_comparisons'], 1)
            self.assertFalse(result['selection_result']['test_predictions_read'])


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] in ('--worker-smoke', '--pipeline-smoke'):
        print(json.dumps(worker_smoke(sys.argv[2], pipeline=sys.argv[1] == '--pipeline-smoke'), indent=2))
    else:
        unittest.main()
