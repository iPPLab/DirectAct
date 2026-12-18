import ast,json,sys,unittest,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'packages/common/src'))
from directact_common.registry import records,get,execution_length

class RegistryContract(unittest.TestCase):
    def test_inspection_without_bound_weights(self):
        result=subprocess.run([sys.executable,str(R/'scripts/checkpoints.py'),'inspect','pi_vla_libero_directact'],check=True,capture_output=True,text=True)
        row=json.loads(result.stdout)
        self.assertEqual(row['id'],'pi_vla_libero_directact')
        self.assertEqual(row['action_dim'],7)
        self.assertIsInstance(row['bound_locally'],bool)
    def test_unique_checkpoint_identities_and_recipes(self):
        rows=records();self.assertEqual(len(rows),10)
        self.assertEqual(len({r['id'] for r in rows}),10)
        for r in rows:
            cfg=get(r['id']);self.assertEqual(cfg['method'],r['method']);self.assertEqual(cfg['action_dim'],r['action_dim'])
            self.assertNotIn('..',Path(r['local_checkpoint']).parts)
            self.assertEqual(cfg['compute_dtype'],'bfloat16')
            self.assertEqual(cfg['denormalize_dtype'],'float32')
    def test_native_dimensions_and_default_budgets(self):
        for r in records():
            dim={'robotwin':14,'libero':7,'franka':8}[r['benchmark']]
            self.assertEqual(r['action_dim'],dim)
            if r['benchmark']=='libero':
                self.assertEqual(r['state_dim'],8);self.assertTrue(r['ema']);self.assertEqual(r['training_updates'],20000)
            if r['benchmark']=='franka':self.assertEqual(r['training_step'],19085);self.assertEqual(r['executed_prefix'],16)
    def test_meanflow_physical_time_vs_embedding_scale(self):
        for r in records():
            if r['method']=='meanflow':
                cfg=get(r['id'])['meanflow'];self.assertEqual(cfg['physical_time_scale'],1.)
                self.assertEqual(cfg['physical_interval_scale'],1.)
                scale=.001 if r['model']=='pi_vla' else 1.
                self.assertEqual(cfg['time_encoding_input_scale'],scale)
                self.assertEqual(cfg['interval_encoding_input_scale'],scale)
    def test_horizon_odd_prefix_schedule(self):
        self.assertEqual([execution_length([7,8],i) for i in range(6)],[7,8,7,8,7,8])
        with self.assertRaises(ValueError):execution_length([0],0)
    def test_main_protocol_cohorts(self):
        d=json.loads((R/'configs/protocols.json').read_text())
        self.assertEqual(d['libero_main']['episodes_per_task'],[100,50,50,100])
        self.assertEqual(d['robotwin_main']['episodes_per_task'],66)
        for name,count in [('standard50',2000),('supplement_spatial_long50',1000)]:
            cases=json.loads((R/'evaluation/libero/protocols'/(name+'.json')).read_text())
            self.assertEqual(len(cases),count);self.assertEqual(len({c['case_id'] for c in cases}),count)
    def test_evaluation_contracts(self):
        rows=json.loads((R/'configs/evaluation.json').read_text())['experiments']
        self.assertEqual(len(rows),10)
        self.assertEqual(len({r['id'] for r in rows}),10)
        for row in rows:
            cfg=get(row['checkpoint_id'])
            self.assertEqual(row['H'],cfg['prediction_horizon'])
        fm=[r for r in rows if r['id']=='robotwin_flow_matching']
        self.assertEqual({r['inference_steps'] for r in fm},{10})
        self.assertEqual({r['checkpoint_id'] for r in fm},{'fastwam_robotwin_flow_matching'})
        self.assertEqual(next(r for r in fm if r['inference_steps']==10)['episodes_per_task'],66)
    def test_public_python_syntax(self):
        for root in ['packages','third_party','scripts','evaluation']:
            for f in (R/root).rglob('*.py'):ast.parse(f.read_text(),str(f))
if __name__=='__main__':unittest.main()
