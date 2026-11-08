"""Actual Parquet and pixel-byte checks on small synthetic T0 cohorts."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments/baselines/tools'))
import t0_semantics as sem

HAS_ARROW = importlib.util.find_spec('pyarrow') is not None


@unittest.skipUnless(HAS_ARROW, 'requires the declared pyarrow dependency')
class CrossProtocolT0(unittest.TestCase):
    def setUp(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name).resolve()
        self.pa,self.pq=pa,pq
        self.pixel=self.root/'cache.bin';self.pixel.write_bytes(b'synthetic pixels')
        self.plans=[]
        for i in range(2):
            base=self.root/str(i);base.mkdir();md=base/'manifests';md.mkdir()
            proto={'sources':[{'name':'native_2d'},{'name':'native_3d'}],
                'source_sampling':{'anchor_source':'native_3d','weights':[.5,.5]},
                'supervision_policy':'introduced_only','global_classes':['CM','PE']+(['X','Y'] if i==0 else ['Y','X']),
                'stages':[{'name':'T0','introduced_classes':['CM','PE']}],
                'data_binding':{'manifest_sha256':{}}}
            for name in ['mimic_t0_train','mimic_t0_dev','ctrate_t0_train','ctrate_t0_dev']:
                row={key:'' for key in sem.IDENTITY_COLUMNS}
                row.update(patient_id='synthetic-patient',study_id=name,source_dataset=name.split('_')[0],
                    native_dimension='native_2d' if name.startswith('mimic') else 'native_3d',
                    raw_path=name,stage_id='T0',processed_path=str(self.pixel),processed_checksum=sem.sha(self.pixel),
                    global_target_vector='1010' if i==0 else '1001',source_valid_label_mask='1111',
                    introduced_label_mask='1100',train_supervision_mask='1100',shared_class_mask='1100')
                path=md/(name+'.parquet')
                pq.write_table(pa.Table.from_pylist([row]),path,compression='NONE' if i==0 else 'zstd')
                proto['data_binding']['manifest_sha256'][name]=sem.sha(path)
            pp=base/'protocol.json';pp.write_text(json.dumps(proto))
            run={key: {'seed':2027} for key in sem.TRAIN_KEYS}
            plan={'run':run,'protocol':str(pp),'data':{'manifest_dir':str(md),'image_cache_dir':str(self.root),'volume_cache_dir':str(self.root)}}
            p=base/'plan.json';p.write_text(json.dumps(plan));self.plans.append(p)

    def tearDown(self):self.tmp.cleanup()

    def mutate_target(self,key,value):
        plan=sem.read(self.plans[1]);proto=sem.read(plan['protocol']);name='mimic_t0_train'
        path=Path(plan['data']['manifest_dir'])/(name+'.parquet');rows=self.pq.read_table(path).to_pylist()
        rows[0][key]=value;self.pq.write_table(self.pa.Table.from_pylist(rows),path)
        proto['data_binding']['manifest_sha256'][name]=sem.sha(path)
        Path(plan['protocol']).write_text(json.dumps(proto))

    def test_equivalent_t0_accepts_future_ontology_and_parquet_byte_differences(self):
        receipt=sem.compare(*self.plans)
        self.assertEqual(receipt['status'],'PASS');self.assertEqual(len(receipt['checks']),4)
        self.assertTrue(all(x['file_sha256'][0]!=x['file_sha256'][1] for x in receipt['checks']))
        path=self.root/'receipt.json';path.write_text(json.dumps(receipt));sem.verify_receipt(path)
        self.pixel.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'changed'):sem.verify_receipt(path)

    def test_observed_current_label_changes_are_rejected(self):
        self.mutate_target('global_target_vector','0001')
        with self.assertRaisesRegex(ValueError,'labels, masks'):sem.compare(*self.plans)

    def test_current_mask_changes_are_rejected(self):
        self.mutate_target('train_supervision_mask','1000')
        with self.assertRaisesRegex(ValueError,'labels, masks'):sem.compare(*self.plans)

    def test_integer_source_dimension_uses_the_correct_cache_root(self):
        plan={'data':{'image_cache_dir':'/synthetic/cxr','volume_cache_dir':'/synthetic/ct'}}
        self.assertEqual(sem.cache_path(plan,{'processed_path':'pixels.npy','native_dimension':2}),Path('/synthetic/cxr/pixels.npy'))
        self.assertEqual(sem.cache_path(plan,{'processed_path':'pixels.npy','native_dimension':3}),Path('/synthetic/ct/pixels.npy'))

    def test_actual_pixel_corruption_is_rejected(self):
        self.pixel.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'cache differs'):sem.compare(*self.plans)

    def test_different_head_order_is_rejected(self):
        plan=sem.read(self.plans[1]);proto=sem.read(plan['protocol'])
        proto['stages'][0]['introduced_classes'].reverse();Path(plan['protocol']).write_text(json.dumps(proto))
        with self.assertRaisesRegex(ValueError,'ontology/order'):sem.compare(*self.plans)


if __name__=='__main__':unittest.main()
