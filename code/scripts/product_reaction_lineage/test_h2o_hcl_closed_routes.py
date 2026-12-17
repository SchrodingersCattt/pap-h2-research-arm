"""Small synthetic regression tests; no production database writes."""
import ast
import unittest
from pathlib import Path

from co2_n2_close_core import local_returns, normalized_replay, stage_partition, occurrence_boundary
from test_co2_n2_closed_routes import Fixture
from validate_co2_n2_closed_routes import displayed_replay


class StagedFixture(Fixture):
    def add(self,cid,graph,atoms,bonds,producer=0,formula=None):
        super().add(cid,graph,atoms,bonds,producer)
        self.components[cid]['formula']=formula


class StagingTests(unittest.TestCase):
    def transfer(self,consumer_frame):
        f=StagedFixture()
        f.add(1,'[H][O]',[0,1],['0-1-1'],formula='HO')
        f.add(2,'[Cl]',[2],[],formula='Cl')
        f.add(3,'[H]',[0],[],1,formula='H')
        f.add(4,'[O]',[1],[],1,formula='O')
        f.add(5,'[H][Cl]',[0,2],['0-2-1'],2,formula='HCl')
        f.event(1,[1],[3,4])
        f.event(2,[2,3],[5])
        f.events[-1]['frame']=consumer_frame
        return f

    def test_short_H_is_exactly_folded_not_deleted(self):
        f=self.transfer(2)
        kept,cycles,_=local_returns(f,f.events,[1,2])
        self.assertFalse(cycles)
        virtual,_,_=normalized_replay(f,kept,[1,2])
        groups,proof=stage_partition(f,virtual,chain_span_frames=5)
        self.assertEqual(len(groups),1)
        left,right,internal=occurrence_boundary(groups[0])
        self.assertEqual(set(left),{1,2})
        self.assertEqual(set(right),{4,5})
        self.assertEqual(set(internal),{3})
        self.assertTrue(proof['short_hydrogen_links'][0]['same_stage'])

    def test_long_H_real_handoff_is_folded_without_lifetime_waiver(self):
        f=self.transfer(20)
        groups,proof=stage_partition(f,f.events,chain_span_frames=5)
        self.assertEqual(len(groups),1)
        self.assertFalse(proof['short_hydrogen_links'])
        self.assertEqual(proof['hydrogen_links'][0]['span_fs'],190)
        self.assertTrue(proof['hydrogen_links'][0]['same_stage'])
        self.assertIn(3,occurrence_boundary(groups[0])[2])

    def test_real_free_Cl_is_retained_between_preparation_and_consumer(self):
        f=StagedFixture()
        f.add(1,'[O][Cl]',[0,1],['0-1-1'],formula='ClO')
        f.add(2,'[H][C]',[2,3],['2-3-1'],formula='CH')
        f.add(3,'[O]',[0],[],1,formula='O')
        f.add(4,'[Cl]',[1],[],1,formula='Cl')
        f.add(5,'[H][Cl]',[1,2],['1-2-1'],2,formula='HCl')
        f.add(6,'[C]',[3],[],2,formula='C')
        f.event(1,[1],[3,4]);f.event(2,[2,4],[5,6]);f.events[-1]['frame']=20
        groups,_=stage_partition(f,f.events,chain_span_frames=5)
        self.assertEqual(len(groups),2)
        self.assertIn(4,occurrence_boundary(groups[0])[1])
        self.assertIn(4,occurrence_boundary(groups[1])[0])
        stages=[]
        for i,g in enumerate(groups,1):
            a,b,_=occurrence_boundary(g)
            stages.append(dict(STEP=i,before=dict(a),after=dict(b),depends_on=[] if i==1 else [1]))
        self.assertEqual(displayed_replay(f,stages,[1,2],5),{3,5,6})
        with self.assertRaises(AssertionError):
            displayed_replay(f,stages[1:],[1,2],5)

    def test_formula_and_unmapped_graph_identity_do_not_delete_bond_exchange(self):
        f=StagedFixture()
        f.add(1,'[H][O][O]',[0,1,2],['0-1-1','1-2-1'],formula='HO2')
        f.add(2,'[H][O][O]',[0,1,2],['0-2-1','1-2-1'],1,formula='HO2')
        f.event(1,[1],[2])
        kept,cycles,_=local_returns(f,f.events,[1])
        self.assertFalse(cycles)
        groups,_=stage_partition(f,kept,chain_span_frames=5)
        self.assertEqual(len(groups),1)
        self.assertNotEqual(f.identity(1),f.identity(2))

    def test_many_initial_sources_cannot_become_one_global_preparation_NET(self):
        f=StagedFixture()
        for i in range(1,7):
            f.add(i,'[C]',[i],[],formula='C')
        previous=1
        for eid,atom in enumerate(range(2,7),1):
            cid=10+eid
            atoms=list(range(1,atom+1))
            bonds=[f'{i}-{i+1}-1' for i in range(1,atom)]
            f.add(cid,'[C]'*atom,atoms,bonds,eid,formula='C'+str(atom))
            f.event(eid,[previous,atom],[cid])
            previous=cid
        groups,_=stage_partition(f,f.events,chain_span_frames=5)
        self.assertGreater(len(groups),1)
        for group in groups:
            left,_,_=occurrence_boundary(group)
            self.assertLessEqual(sum(f.comp(c)['producer']==0 for c in left),4)

    def test_new_scripts_parse(self):
        here=Path(__file__).resolve().parent
        for name in ('build_h2o_hcl_closed_routes.py','validate_h2o_hcl_closed_routes.py',
                     'test_h2o_hcl_closed_routes.py'):
            ast.parse((here/name).read_text(),filename=name)


if __name__=='__main__':
    unittest.main()