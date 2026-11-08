"""Original reference stream/union and initialization contracts on synthetic metadata."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/baselines/tools'))
import local_references
import local_run
import test_runtime_preparation as fixtures

HAS_TORCH=importlib.util.find_spec('torch') is not None


@unittest.skipUnless(HAS_TORCH,'requires the declared torch dependency')
class LocalReferences(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=fixtures.MaterializedPreparationTests;cls.f.setUpClass()
        cls.workspace=cls.f.workspace

    @classmethod
    def tearDownClass(cls):cls.f.tearDownClass()

    @contextlib.contextmanager
    def runtime(self,kind):
        """Use each historical runtime in isolation, as the CLI subprocess does."""
        def owned(name):return name=='remcil' or name.startswith('remcil.') or name=='sfull_engine'
        saved_modules={name:module for name,module in sys.modules.items() if owned(name)}
        saved_path=list(sys.path)
        for name in saved_modules:sys.modules.pop(name)
        code='joint-references' if kind=='joint' else 'unified-vs-separate-20260919'
        sys.path[:0]=[str(self.workspace/'MD-MCIL/code'/code/'src'),
                     str(self.workspace/local_run.REL/'scripts')]
        try:
            from remcil.training.runner import RunPlan
            yield RunPlan
        finally:
            for name in list(sys.modules):
                if owned(name):sys.modules.pop(name)
            sys.modules.update(saved_modules)
            sys.path[:]=saved_path

    def args(self,name,kind,method='mas',source=None):
        args=self.f.args(self.f,name)
        args.kind=kind;args.method=method;args.source=source;args.seed=2028
        args.t0_only=False;args.t0_identity=None
        return args

    @staticmethod
    def provider(plan):
        from remcil.data.manifest_dataset import ManifestRow
        from remcil.data.labels import encode_sample_labels
        spec=plan.spec
        class Dataset:
            def __init__(self,source,stage):
                self.spec=spec;self.source=source;self.stage=spec.get_stage(stage)
                self.split='train';self.scope='supervision';self.rows=[]
                for index in range(5):
                    key=f'{source}-{stage}-{index}'
                    observation={name:index%2 for name in spec.global_classes}
                    encoded=encode_sample_labels(spec,stage,source,observation)
                    bits=''.join('1' if x else '0' for x in encoded.valid_label_mask)
                    self.rows.append(ManifestRow(patient_id=key,study_id=key if source=='native_2d' else '',
                      dicom_id=key if source=='native_2d' else '',scan_id=key if source=='native_3d' else '',
                      reconstruction_id='',raw_path='synthetic/'+key,observations=observation,
                      supervision_bits=bits,stage_id=stage,processed_path='synthetic/cache',
                      processed_checksum='a'*64,qc_status='ok'))
            def __len__(self):return len(self.rows)
            def _check_mask_agreement(self,row,mask):
                if row.supervision_bits!=''.join('1' if x else '0' for x in mask):raise ValueError('mask differs')
            def __getitem__(self,index):raise AssertionError('Preparing metadata must not decode pixels')
        provider=types.SimpleNamespace(spec=spec,name='manifest',limit_rows=None,test_cohort='silver',
                   assert_formal_ready=lambda:None)
        provider._dataset=lambda source,stage,split,scope:Dataset(source,stage)
        provider.train_datasets=lambda stage:{source:Dataset(source,stage) for source in spec.source_names}
        return provider

    def test_joint_and_source_streams_prepare_without_model_or_images(self):
        for kind,method,source in [('joint','mas',None),('sfull','mas','native_2d'),('sfull','joint','native_3d')]:
            with self.runtime(kind) as RunPlan:
                import remcil.models.factory as factory
                args=self.args('ref_'+kind+'_'+method,kind,method,source)
                with patch.object(RunPlan,'build_provider',self.provider), patch.object(factory,'build_initial_model',side_effect=AssertionError('no model in preparation')):
                    with contextlib.redirect_stdout(io.StringIO()):local_references.prepare(args,ROOT)
                cfg=local_run.read(args.output/'reference.json');job=local_run.read(args.output/'job.json')
                self.assertEqual(job['expected_new_updates'],27170)
                if kind=='joint':
                    self.assertEqual(cfg['max_steps'],27170)
                    self.assertEqual(set(cfg['union_manifest_sha256']),{'native_2d','native_3d'})
                else:
                    import gzip
                    total=0
                    for stream in cfg['streams'].values():
                        with gzip.open(stream,'rt') as handle:record=json.load(handle)
                        self.assertEqual(len(record['batches']),record['total_steps'])
                        self.assertTrue(all(len(batch)>0 for batch in record['batches']))
                        self.assertTrue(all(0<=i<record['samples'] for batch in record['batches'] for i in batch))
                        total+=record['total_steps']
                    self.assertEqual(total,27170)
                result=subprocess.run([sys.executable,str(ROOT/'experiments/baselines/tools/run_reference.py'),
                     '--job',str(args.output/'job.json'),'--freeze-only'],capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)

    def test_source_t0_binding_and_ft_adoption_contract(self):
        import torch
        args=self.args('source_t0','sfull','mas','native_2d');args.t0_only=True
        with self.runtime('sfull') as RunPlan, patch.object(RunPlan,'build_provider',self.provider):
            with contextlib.redirect_stdout(io.StringIO()):local_references.prepare(args,ROOT)
            config=args.output/'reference.json'
            checkpoint=args.output/'tiny_synthetic_T0.pt'
            raw={'stage':'T0','consolidated':True,'cursor':9050,'config_sha256':local_run.digest(config),
                 'model':{'synthetic.weight':torch.tensor([1.])},'method':{'omega':torch.tensor([.5])},
                 'optimizer':{'synthetic':True},'scheduler':{},'rng':{'synthetic':True}}
            torch.save(raw,checkpoint)
            binding=types.SimpleNamespace(config=config,checkpoint=checkpoint,output=args.output/'identity.json')
            with contextlib.redirect_stdout(io.StringIO()):local_references.bind(binding)
            target=self.args('source_ft','sfull','vanilla','native_2d');target.t0_identity=binding.output
            with contextlib.redirect_stdout(io.StringIO()):local_references.prepare(target,ROOT)
            job=local_run.read(target.output/'job.json');cfg=local_run.read(target.output/'reference.json')
            self.assertEqual(job['expected_new_updates'],18120)
            self.assertEqual(cfg['T0_import'],str(checkpoint))
            checkpoint.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'asset changed'):
                local_references.verify_binding(binding.output)


    def test_source_initialization_binds_once_and_detects_change(self):
        with self.runtime('sfull'):
            import sfull_engine
            path=self.f.root/'initialization_fixture';path.mkdir()
            plan=path/'plan.json';plan.write_text('{}')
            cfg={'reproduction_mode':'local','seed':2028,'source':'native_2d','method':'mas','plan':str(plan)}
            sfull_engine.bind_initialization(cfg,path,'a'*64)
            sfull_engine.bind_initialization(cfg,path,'a'*64)
            with self.assertRaisesRegex(ValueError,'initialization drift'):
                sfull_engine.bind_initialization(cfg,path,'b'*64)


if __name__=='__main__':unittest.main()
