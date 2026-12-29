import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from smoke import fixture, fake
from core import Split, read, sha
import exhaustive
import retrieval
import preflight
import verify

class Release(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p=fixture(Path(self.tmp.name))
    def test_disconnect_resumes_only_missing_sources(self):
        p=self.p
        calls=[]
        def interrupted(prem,hyp,batch):
            calls.append(len(prem))
            if len(calls)==4:raise ConnectionError("simulated disconnect")
            return fake(prem,hyp,batch)
        with self.assertRaises(ConnectionError):exhaustive.run(p,"val",(interrupted,{"fixture":True}))
        self.assertFalse(p.stamp("04a_val").exists())
        files=list((p.pred/"val").glob("*.npz"))
        self.assertEqual(len(files),3)
        before={f:(sha(f),f.stat().st_mtime_ns) for f in files}
        resumed=[]
        def count(prem,hyp,batch):
            resumed.append(len(prem))
            return fake(prem,hyp,batch)
        exhaustive.run(p,"val",(count,{"fixture":True}))
        self.assertEqual(len(resumed),6)
        self.assertEqual(before,{f:(sha(f),f.stat().st_mtime_ns) for f in files})
        self.assertEqual(verify.check_dense(p,"val")["pairs"],216)
    def test_duplicates_and_incomplete_output(self):
        p=self.p
        f=p.root/"results/predictions/similarity_val.jsonl"
        original=f.read_text()
        f.write_text(original+original.splitlines()[0]+"\n")
        with self.assertRaisesRegex(ValueError,"Duplicate"):Split(p,"val")
        f.write_text(original)
        exhaustive.run(p,"val",(fake,{"fixture":True}))
        f=next((p.pred/"val").glob("*.npz"))
        with np.load(f) as src: data={k:src[k] for k in src.files}
        data["prob"]=data["prob"][:,1:,:]
        np.savez_compressed(f,**data)
        self.assertFalse(p.valid("04a_val"))
        with self.assertRaises(ValueError):exhaustive.validate(f,Split(p,"val"),data["source_id"].item())
        exhaustive.run(p,"val",(fake,{"fixture":True}))
        self.assertTrue(p.valid("04a_val"))
    def test_validation_only_policies(self):
        p=self.p
        for sp in ("val","test"):exhaustive.run(p,sp,(fake,{"fixture":True}))
        old=retrieval.frame
        expected=retrieval.policies(p,old(p,"val"))
        seen=[]
        def flip(project,sp):
            df=old(project,sp)
            if sp=="test":
                seen.append(read(p.retr/"validation_policies.json"))
                df["y"]=1-df.y
            return df
        with patch.object(retrieval,"frame",side_effect=flip):retrieval.analyze(p)
        self.assertEqual(seen,[expected])
        self.assertEqual(read(p.retr/"validation_policies.json"),expected)
    def test_preflight_counts(self):
        r=preflight.inventory(self.p)
        self.assertEqual(r["total_pairs"],432)
        self.assertEqual(r["estimates"]["raw_float32_probability_bytes"],5184)
        self.assertEqual(r["splits"]["val"]["overlapping_pairs"],156)
