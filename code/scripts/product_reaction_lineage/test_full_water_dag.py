"""Small independent tests for event partitioning and formula cancellation."""
import random
import unittest

from complete_water_chains import closure
from full_water_dag import partition, reaction


class EventTests(unittest.TestCase):
    def test_partition_matches_atom_closure(self):
        rng=random.Random(260925)
        for _ in range(200):
            owners=[]
            components={}
            cid=0
            for side in range(2):
                shuffled=list(range(40))
                rng.shuffle(shuffled)
                owner={}
                while shuffled:
                    n=rng.randint(1,min(12,len(shuffled)))
                    aa=tuple(shuffled[:n])
                    del shuffled[:n]
                    cid+=1
                    c=dict(id=cid,atoms=aa)
                    components[cid]=c
                    for a in aa:
                        owner[a]=c
                owners.append(owner)
            left,right=owners
            before,after=partition(left[0],left,right)
            reference=closure({0},{a:c['id'] for a,c in left.items()},
                {a:c['id'] for a,c in right.items()},components)
            self.assertEqual(reference,{a for c in before for a in c['atoms']})
            self.assertEqual(reference,{a for c in after for a in c['atoms']})

    def test_independent_spectator_not_in_event(self):
        a=dict(id=1,atoms=(0,1))
        spectator=dict(id=2,atoms=(2,3))
        b=dict(id=3,atoms=(0,))
        c=dict(id=4,atoms=(1,))
        before,after=partition(a,{0:a,1:a,2:spectator,3:spectator},
            {0:b,1:c,2:spectator,3:spectator})
        self.assertEqual({v['id'] for v in before},{1})
        self.assertEqual({v['id'] for v in after},{3,4})

    def test_zero_count_formula_spectator_removed(self):
        before=[dict(formula=x) for x in ('H2O','HO','H')]
        after=[dict(formula=x) for x in ('H2O','H2O')]
        self.assertEqual(reaction(before,after),'H + HO -> H2O')
        self.assertIsNone(reaction(before,before))


if __name__=='__main__':
    unittest.main()