import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from core import stratified
from exhaustive import score_source
from retrieval import claim_scores


class Methods(unittest.TestCase):
    def test_balanced_and_proportional(self):
        groups={"a":list(map(str,range(50))),"b":["b","c"],"c":["x","y","z"]}
        for balanced in [True,False]:
            a=stratified(groups,12,42,balanced)
            self.assertEqual(len(set(a)),12)
            self.assertEqual(a,stratified(groups,12,42,balanced))
            self.assertTrue(all(set(x)&set(a) for x in groups.values()))

    def test_oom_retries_and_order(self):
        calls=[]
        def model(prem,hyp,batch):
            calls.append(batch)
            if batch>2: raise MemoryError()
            return np.array([[0,0,(int(u)+int(q))/100] for u,q in zip(prem,hyp)],np.float32)
        result,batch,failed=score_source([{"text":str(i)} for i in range(9)],[{"text":str(i)} for i in range(7)],
              model,8,lambda e:isinstance(e,MemoryError),lambda:None)
        self.assertEqual(failed,[8,4])
        self.assertEqual(batch,2)
        np.testing.assert_allclose(result[:,:,2],np.add.outer(range(9),range(7))/100)

    def test_failure_at_batch_one(self):
        def fail(*args):raise MemoryError()
        with self.assertRaises(MemoryError):
            score_source([{"text":"a"}],[{"text":"b"}],fail,1,lambda e:True,lambda:None)

    def test_ties_and_censoring(self):
        q=dict(claim_id="a",source_id="s",task_type="x",y=0,has_conflict=0,has_baseless=0,all_implicit_true=0)
        rank=[2,1,0,4,3]
        a=np.tile([.3,.5,.2],(8,1)).astype(np.float32)
        d=SimpleNamespace(nli={"a":dict(per_unit=[[j,*a[j]] for j in rank],s_unsup=.8,s_con=.3)},
                          sim={"a":dict(topk_unit_idx=rank)})
        hit=claim_scores(d,q,a)
        self.assertEqual(hit["rr5"],1)
        a[6]=[.1,.1,.8]
        miss=claim_scores(d,q,a)
        self.assertFalse(miss["hit5"])
        self.assertEqual((miss["rr5"],miss["rr_lower"],miss["rr_upper"]),(0,1/8,1/6))
        self.assertAlmostEqual(miss["entailment_gap"],.6,6)

