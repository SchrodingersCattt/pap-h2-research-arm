"""Negative publication tests: atom balance alone must not approve dangling H."""
import copy
import unittest

from co2_n2_close_core import (Database, complete_hydrogen_handoffs,
    inventory_replay, occurrence_boundary, stage_partition)
from orphan_h_publication import describe_handoff, publication_check


class TinyDatabase:
    expand = Database.expand

    def __init__(self, lifetime=120, death=None, terminal=False):
        self.components = {
            1: dict(formula='CH', atoms=[0,1], bonds=['0-1-1'], producer=0, born_frame=0),
            2: dict(formula='O2', atoms=[2,3], bonds=['2-3-1'], producer=0, born_frame=0),
            3: dict(formula='C', atoms=[1], bonds=[], producer=1, born_frame=1),
            4: dict(formula='H', atoms=[0], bonds=[], producer=1, born_frame=1),
            5: dict(formula='O', atoms=[2], bonds=[], producer=2, born_frame=2),
            6: dict(formula='O', atoms=[3], bonds=[], producer=2, born_frame=2),
            7: dict(formula='HO', atoms=[0,2], bonds=['0-2-1'], producer=3,
                    born_frame=1+lifetime//10),
        }
        self.records = {
            1: dict(id=1,frame=1,before=[1],after=[3,4]),
            2: dict(id=2,frame=2,before=[2],after=[5,6]),
            3: dict(id=3,frame=1+lifetime//10,before=[4,5],after=[7]),
        }
        if terminal:
            del self.records[3]
        if death is not None:
            self.components[8] = dict(self.components[3],producer=4,born_frame=death)
            self.records[4] = dict(id=4,frame=death,before=[3],after=[8])
        self.consumers = {c:e['id'] for e in self.records.values() for c in e['before']}

    def comp(self,cid):
        return self.components[cid]

    def event(self,eid):
        return self.records[eid]

    def identity(self,cid):
        c=self.comp(cid)
        return c['formula'],tuple(c['atoms']),tuple(c['bonds'])

    def load_consumers(self,horizon):
        pass


def route(db,events,fold=True):
    groups = stage_partition(db,events,chain_span_frames=5)[0] if fold else [[e] for e in events]
    steps=[]
    for i,g in enumerate(groups,1):
        a,b,_=occurrence_boundary(g)
        steps.append(dict(STEP=i,event_ids=[e['id'] for e in g],before=dict(a),after=dict(b)))
    return dict(target=dict(component=3),raw_event_ids=[e['id'] for e in events],
                retained_events=events,steps=steps)


class HydrogenCorrectionTests(unittest.TestCase):
    def test_user_donor_acceptor_nets_are_lifetime_independent(self):
        from collections import Counter
        for donor, acceptor, residue, product, donor_atoms, acceptor_atoms in (
                ('HCl', 'NH3', 'Cl', 'NH4', [0,1], [2,3,4,5]),
                ('CH4', 'HO', 'CH3', 'H2O', [0,1,6,7,8], [2,3])):
            for lifetime in (10,120,2000):
                with self.subTest(donor=donor, lifetime=lifetime):
                    db=TinyDatabase(lifetime)
                    db.components={
                        1:dict(formula=donor,atoms=donor_atoms,
                            bonds=[f'1-{a}-1' for a in donor_atoms if a!=1],producer=0,born_frame=0),
                        2:dict(formula=acceptor,atoms=acceptor_atoms,
                            bonds=[f'2-{a}-1' for a in acceptor_atoms if a!=2],producer=0,born_frame=0),
                        3:dict(formula=residue,atoms=donor_atoms[1:],
                            bonds=[f'1-{a}-1' for a in donor_atoms[2:]],producer=1,born_frame=1),
                        4:dict(formula='H',atoms=[0],bonds=[],producer=1,born_frame=1),
                        7:dict(formula=product,atoms=[0]+acceptor_atoms,
                            bonds=['0-2-1']+[f'2-{a}-1' for a in acceptor_atoms if a!=2],
                            producer=3,born_frame=1+lifetime//10)}
                    db.records={1:dict(id=1,frame=1,before=[1],after=[3,4]),
                        3:dict(id=3,frame=1+lifetime//10,before=[4,2],after=[7])}
                    db.consumers={c:e['id'] for e in db.records.values() for c in e['before']}
                    es,roots,_=complete_hydrogen_handoffs(db,dict(component=3))
                    inventory_replay(db,es,roots)
                    r=route(db,es)
                    self.assertEqual(publication_check(db,r)['status'],'PASS')
                    self.assertEqual(len(r['steps']),1)
                    s=r['steps'][0]
                    self.assertEqual(Counter({db.comp(c)['formula']:n for c,n in s['before'].items()}),
                                     Counter([donor,acceptor]))
                    self.assertEqual(Counter({db.comp(c)['formula']:n for c,n in s['after'].items()}),
                                     Counter([residue,product]))
                    proof=describe_handoff(db,4)
                    self.assertEqual((proof['atom'],proof['producer'],proof['consumer']),(0,1,3))
                    self.assertEqual(proof['donor']['neighbors'],[1])
                    self.assertEqual(proof['acceptors'],[dict(component=2,formula=acceptor,neighbors=[2])])
                    self.assertEqual(proof['product']['component'],7)

    def test_missing_bonds_and_wrong_capture_rejected(self):
        for component,field,value in ((1,'bonds',[]),(7,'bonds',[]),
                (7,'atoms',[99,2]),(5,'atoms',[99]),(1,'atoms',[99,1])):
            with self.subTest(component=component,field=field):
                db=TinyDatabase()
                db.components[component][field]=value
                with self.assertRaises(AssertionError):
                    describe_handoff(db,4)

    def test_missing_preparation_rejected_even_with_folded_H(self):
        db=TinyDatabase()
        with self.assertRaisesRegex(AssertionError,'preparation'):
            publication_check(db,route(db,[db.event(1),db.event(3)]))

    def test_wrong_same_formula_occurrence_rejected(self):
        db=TinyDatabase()
        db.components[9]=dict(db.components[4],atoms=[99])
        db.records[3]['before'][0]=9
        with self.assertRaisesRegex(AssertionError,'occurrence'):
            describe_handoff(db,4)

    def test_multi_neighbor_capture_reports_all_components(self):
        db=TinyDatabase()
        db.records[3]['before'].append(6)
        db.components[7]['atoms'].append(3)
        db.components[7]['bonds'].append('0-3-1')
        proof=describe_handoff(db,4)
        self.assertEqual([a['component'] for a in proof['acceptors']],[5,6])
        self.assertEqual(proof['product']['neighbors'],[2,3])

    def test_balanced_60_and_120fs_dangling_H_is_not_ready(self):
        for lifetime in (60,120):
            db=TinyDatabase(lifetime)
            es,roots=db.expand([3])
            self.assertIn(3,inventory_replay(db,es,roots))
            check=publication_check(db,route(db,es))
            self.assertEqual(check['status'],'NOT_READY')
            self.assertEqual(check['unresolved_raw_H_exits'][0]['residence_fs'],lifetime)
            self.assertEqual(check['unresolved_raw_H_exits'][0]['consumer'],3)

    def test_missing_consumer_precursor_added_to_frame_zero(self):
        db=TinyDatabase()
        es,roots,added=complete_hydrogen_handoffs(db,dict(component=3,birth_frame=1))
        self.assertEqual([e['id'] for e in es],[1,2,3])
        self.assertEqual(roots,[1,2])
        self.assertEqual(added[0]['residence_fs'],120)
        check=publication_check(db,route(db,es))
        self.assertEqual(check['status'],'PASS')
        self.assertEqual(check['long_H_occurrences'],1)
        with self.assertRaises(AssertionError):
            inventory_replay(db,[es[0],es[2]],roots)

    def test_lifetime_is_not_a_waiver_for_sourced_boundary(self):
        db=TinyDatabase()
        es,_,_=complete_hydrogen_handoffs(db,dict(component=3))
        check=publication_check(db,route(db,es,fold=False))
        self.assertFalse(check['unresolved_raw_H_exits'])
        self.assertEqual(check['bare_H_steps'],2)
        self.assertEqual(check['status'],'NOT_READY')

    def test_target_death_not_arbitrary_plus_five_is_limit(self):
        db=TinyDatabase(death=6)
        es,roots,added=complete_hydrogen_handoffs(db,dict(component=3))
        self.assertEqual([e['id'] for e in es],[1])
        self.assertFalse(added)
        self.assertIn(3,inventory_replay(db,es,roots))
        check=publication_check(db,route(db,es))
        self.assertEqual(check['target_presence_horizon'],5)
        self.assertIn('disappearance',check['unresolved_raw_H_exits'][0]['scope_limit'])
        self.assertEqual(check['status'],'NOT_READY')

    def test_terminal_H_retained_censored_and_not_ready(self):
        db=TinyDatabase(terminal=True)
        es,_,_=complete_hydrogen_handoffs(db,dict(component=3))
        check=publication_check(db,route(db,es))
        self.assertTrue(check['raw_H_fates'][0]['censored'])
        self.assertEqual(check['status'],'NOT_READY')
        self.assertTrue(check['bare_H_boundaries'])

    def test_wrong_atom_H_alias_is_rejected(self):
        db=TinyDatabase()
        es,_,_=complete_hydrogen_handoffs(db,dict(component=3))
        r=route(db,es)
        db.components[9]=dict(db.components[4],atoms=[99])
        r=copy.deepcopy(r)
        r['retained_events'][-1]['before'][0]=9
        with self.assertRaisesRegex(AssertionError,'wrong-atom'):
            publication_check(db,r)

    def test_unsourced_H_reactant_not_approved(self):
        db=TinyDatabase()
        es=[db.event(2),db.event(3)]
        check=publication_check(db,route(db,es))
        self.assertEqual(check['unsourced_H'],[4])
        self.assertEqual(check['status'],'NOT_READY')

    def test_dependency_cycle_contraction_keeps_alternate_preparation(self):
        db=TinyDatabase()
        # H edge 1->3, alternate non-H path 1->2->3. H contraction must
        # close the quotient SCC, not emit a cyclic staged dependency graph.
        db.records[1]['after']=[3,4,2]
        groups,_=stage_partition(db,list(db.records.values()),chain_span_frames=5)
        self.assertEqual(len(groups),1)
        self.assertEqual({e['id'] for e in groups[0]},{1,2,3})

    def test_large_mandatory_H_cluster_not_truncated_or_called_ready(self):
        db=TinyDatabase()
        db.components={
            1:dict(formula='CH26',atoms=list(range(27)),bonds=[f'0-{i}-1' for i in range(1,27)],producer=0,born_frame=0),
            3:dict(formula='C',atoms=[0],bonds=[],producer=1,born_frame=1)}
        db.records={1:dict(id=1,frame=1,before=[1],after=[3])}
        for i in range(26):
            h,o,ho=100+i,200+i,300+i
            eid=i+2
            db.components[h]=dict(formula='H',atoms=[i+1],bonds=[],producer=1,born_frame=1)
            db.components[o]=dict(formula='O',atoms=[i+27],bonds=[],producer=0,born_frame=0)
            db.components[ho]=dict(formula='HO',atoms=[i+1,i+27],bonds=[f'{i+1}-{i+27}-1'],producer=eid,born_frame=eid)
            db.records[1]['after'].append(h)
            db.records[eid]=dict(id=eid,frame=eid,before=[h,o],after=[ho])
        db.consumers={c:e['id'] for e in db.records.values() for c in e['before']}
        es,roots,_=complete_hydrogen_handoffs(db,dict(component=3))
        inventory_replay(db,es,roots)
        r=route(db,es)
        self.assertEqual(len(r['steps']),1)
        self.assertEqual(len(r['steps'][0]['event_ids']),27)
        check=publication_check(db,r)
        self.assertEqual(check['hydrogen_display_status'],'NO_BARE_H')
        self.assertEqual(check['status'],'NOT_READY')
        self.assertEqual(check['broad_NETs'][0]['events'],27)


if __name__=='__main__':
    unittest.main()