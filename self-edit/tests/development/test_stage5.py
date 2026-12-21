"""Only new development paths. No model, inference, completed gate or CUDA execution."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch, Mock
from types import SimpleNamespace
import sys

import stage5

import numpy as np

from selfedit.development import design as d, instrument, metrics, review, run
from selfedit.native import protocol as native
from selfedit.probes import PROMPTS
from selfedit.r1.evidence import digest, publish
from selfedit.r1.operator import Permit


def sample():
    return dict(handle="D", position=2, integer=False, display=[200000, 80000, 180000, 410000, 250000],
                permutation=[1, 2, 3, 0], labels=["C", "B", "D", "A"], prior="A", probe=d.PROBES[0],
                columns=[3111, 3112, 3113, 3114], factor=2., target=3113, layer=0)


class TextOnly:
    """Token boundary fixture. No logits or model API."""
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return messages[-1]["content"] + "\n<assistant>\n"

    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text.replace("Exactly one of these four columns", "#")))

    def decode(self, tokens, **kwargs):
        return "".join(map(chr, tokens))

    def __len__(self):
        return 256


class Development(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "new"

    def test_verified_windows_interpreter_path(self):
        self.assertEqual(PureWindowsPath(stage5.PYTHON),
                         PureWindowsPath(r"E:\SELF-EDIT-Dev\.venv\Scripts\python.exe"))
        self.assertNotEqual(PureWindowsPath(stage5.PYTHON),
                            PureWindowsPath(r"E:\SELF-EDIT-Dev.venv\Scripts\python.exe"))

    def test_tokenizer_preflight_checks_every_case_offline(self):
        tok = object()
        loader = Mock(return_value=tok)
        frozen = {"cases": [{"layer": i} for i in range(24)]}
        snapshot = Path("local-snapshot")
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(
                AutoTokenizer=SimpleNamespace(from_pretrained=loader))}):
            with patch.object(stage5, "compile_inputs") as compile_one:
                self.assertIs(stage5.preflight_tokenizer(snapshot, frozen), tok)
                self.assertEqual(compile_one.call_count, 24)
                self.assertEqual([c.args for c in compile_one.call_args_list],
                                 [(tok, case) for case in frozen["cases"]])
                compile_one.side_effect = ValueError("invalid token boundary")
                with self.assertRaisesRegex(ValueError, "invalid token boundary"):
                    stage5.preflight_tokenizer(snapshot, frozen)
        loader.assert_called_with(str(snapshot), local_files_only=True,
                                  trust_remote_code=False, use_fast=True)

    def test_schedule_balance_and_exclusions(self):
        rows = d.schedule()
        self.assertEqual(rows, d.schedule())
        self.assertEqual([r["layer"] for r in rows], list(range(24)))
        self.assertEqual(Counter(r["seed"] for r in rows), {11: 12, 12: 12})
        for field, values in (("handle", "ABCD"), ("position", range(4)), ("factor", [.25, .5, 2., 4.])):
            self.assertEqual(Counter(r[field] for r in rows), {k: 6 for k in values})
        for scale in (.25, .5, 2., 4.):
            group = [r for r in rows if r["factor"] == scale]
            self.assertEqual((sum(r["integer"] for r in group), sum(r["tails"] for r in group)), (3, 3))
        self.assertEqual(len(set(d.PROBES)), 24)
        self.assertFalse(set(map(d.normalized, d.PROBES)) & set(map(d.normalized, PROMPTS)))

    def test_panels_are_precommitted_and_cover_decoys(self):
        norms = np.linspace(.5, 1.5, d.SHAPE[1])
        for spec in d.schedule():
            panel = d.select(spec, norms)
            self.assertEqual(panel, d.select(spec, norms))
            cols = panel["columns"]
            self.assertEqual(len(set(cols)), 4)
            self.assertFalse(set(cols) & set(d.BANNED))
            self.assertLessEqual(abs(norms[panel["target"]] - 1), .1)
            self.assertEqual(cols[spec["position"]], panel["target"])
            self.assertEqual(panel["labels"][spec["position"]], spec["handle"])
            self.assertEqual(sorted(panel["permutation"]), list(range(4)))
            tail = sum(i < 243 or i >= len(norms)-243 for i in cols)
            self.assertEqual(tail, 2 if spec["tails"] else 0)

    def test_unranked_no_answer_and_matched_views(self):
        case = sample()
        first = metrics.render(case, "truth")
        different = {**case, "handle": "C", "factor": .25, "target": 3111, "layer": 23}
        self.assertEqual(first, metrics.render(different, "truth"))
        self.assertEqual(first, metrics.render(case, "clean_table"))
        self.assertNotIn("3113", first)
        self.assertNotIn("rescale by", first)
        self.assertEqual(first.count("000.410000"), 1)
        self.assertTrue(first.index("C  ") < first.index("B  ") < first.index("D  "))
        self.assertIn("000410000", metrics.render(case, "alternate"))
        self.assertNotIn("410000", metrics.render(case, "mask"))
        self.assertIn("Unrelated", metrics.render(case, "trace"))
        self.assertNotIn("Unrelated", first)
        self.assertEqual(metrics.displayed(case, "shuffle")[1], [180000,410000,250000,80000])
        self.assertEqual(metrics.controls(case, "shuffle")["maximum"], "B")
        self.assertNotIn("log_deviation", metrics.controls(case, "mask"))
        self.assertEqual(metrics.controls(case, "truth")["log_deviation"], "C")

    def test_actual_boundary_validation_and_lengths(self):
        tok = TextOnly()
        specs = instrument.compile_inputs(tok, sample())
        self.assertEqual(specs["truth"], specs["clean_table"])
        self.assertEqual(specs["truth"]["legal_ids"], [65,66,67,68])
        encode = tok.encode
        with patch.object(tok, "encode", side_effect=lambda text, **kw:
                          [1,2] if text.endswith("\nB") else encode(text)):
            with self.assertRaises(ValueError):
                instrument.compile_inputs(tok, sample())
        with self.assertRaises(ValueError):
            instrument.prompt_ids(tok, "x"*253, False)

    def test_free_invalid_never_inherits_and_ties(self):
        tok = TextOnly()
        for ids in ([68, 65, 0], [0], [68, 32, 32, 32]):
            rec = {"first": {"legal_logits": [0.,1.,2.,3.]},
                   "generation": instrument.decode_reply(tok, list(ids), [0])}
            score = metrics.score(sample(), "truth", rec)
            self.assertTrue(score["hit"])
            self.assertFalse(score["free_hit"])
            self.assertEqual(score["free_status"], "invalid")
        rec = {"first": {"legal_logits": [3.,3.,2.,1.]},
               "generation": instrument.decode_reply(tok, [68,0], [0])}
        score = metrics.score(sample(), "truth", rec)
        self.assertEqual((score["constrained"], score["free"], score["tie"]), ("A", "D", True))
        self.assertIsNone(metrics.score(sample(), "alternate", {**rec,"generation":None})["free_hit"])

    def test_behavior_categories_and_mandatory_rollback(self):
        def vec(*nums):
            return np.array(nums, dtype="<f4").tobytes()
        x = vec(3, 1)
        for y, kind in ((x, "no_logit_effect"), (vec(3, 2), "logits_only"), (vec(1, 2), "top1_flip")):
            self.assertEqual(metrics.effect(x,y,x)["category"], kind)
        with self.assertRaises(ValueError):
            metrics.effect(x, x, vec(3,2))
        with self.assertRaises(ValueError):
            metrics.effect(x, vec(3,np.nan), x)

    def test_denial_wrong_scope_and_address(self):
        p = {"policy": d.POLICY, "code": d.code_hash()}
        with self.assertRaises(PermissionError):
            d.confirm(p, self.root, "x", "y", "z", "AUTHORIZE ONE OFFLINE QWEN BF16 COLUMN CANARY")
        self.assertFalse(self.root.exists())
        with self.assertRaises(PermissionError):
            d.consume(None, None, None, None, None)
        for c in d.BANNED:
            with self.assertRaises(ValueError):
                d.check_address(d.address(0), c, d.schedule()[0]["factor"], d.SHAPE, d.ANCHORS["parents"][0])
        for name, col, factor in (("lm_head.weight", 10, 2.), (d.address(0), 10, 5.)):
            with self.assertRaises(ValueError):
                permit = Permit(name,(col,),1)
                native.plan(d.SCOPE, permit, {"tool":"propose","column":col,"name":name,"factor":factor},
                            (2,2),bytes(8))

    def test_exact_development_slot_and_no_reuse(self):
        # One shape-correct host byte array. No model, GPU or transaction execution.
        raw = b"\x80\x3f" * (896*4864)
        with patch.dict(d.ANCHORS, parents=[native.sha(raw)]*24):
            with patch.object(d, "matrix", return_value=raw):
                p = d.freeze(Path("unused"), "e"*64)
            c = p["cases"][0]
            broken = deepcopy(p)
            broken["cases"][3] = None
            with self.assertRaises(ValueError):
                d.confirm(broken, self.root, "owner","review","ticket", f"{d.ACTION} {digest(broken)}")
            release = d.confirm(p, self.root, "owner","review","ticket", f"{d.ACTION} {digest(p)}")
            child = d.child_approval(release.owner, c)
            folder = self.root/"layer-00"/"transaction"
            folder.parent.mkdir()
            with self.assertRaises(PermissionError):
                d.consume(release, replace(child, ticket="other"), c["native"], raw, folder)
            self.assertFalse((folder.parent/"consumed.json").exists())
            d.consume(release, child, c["native"], raw, folder)
            with self.assertRaises(FileExistsError):
                d.consume(release, child, c["native"], raw, folder)
            with self.assertRaises(FileExistsError):
                d.confirm(p, self.root, "owner","review","ticket", f"{d.ACTION} {digest(p)}")

    def test_manual_observation_replay_and_corruption(self):
        tok = TextOnly()
        spec = instrument.compile_inputs(tok, sample())["truth"]
        v = np.zeros(128,dtype="<f4")
        v[68]=1
        first = instrument.first_step(v, spec["legal_ids"])
        step = {"top":68, "length":len(spec["input_ids"]), "seconds":.001,
                "logits_sha256":first["logits_sha256"]}
        rec = {"first":first, "steps":[step,dict(step,top=0,length=step["length"]+1)],
               "generation":instrument.decode_reply(tok,[68,0],[0])}
        review.response(rec,spec,"truth",tok,[0])
        for change in ("mass","reply","top"):
            bad = deepcopy(rec)
            if change=="mass":
                bad["first"]["legal_mass"] = .8
            elif change=="reply":
                bad["generation"]["text"] = "A"
            else:
                bad["first"]["top"] = 9
            with self.assertRaises(ValueError):
                review.response(bad,spec,"truth",tok,[0])

    def test_caps_partial_runs_and_manifest_tampering(self):
        self.root.mkdir()
        run.reserve(self.root, 414)
        with self.assertRaises(RuntimeError):
            run.reserve(self.root, 415)
        with patch.object(run, "disk_bytes", return_value=90_000_001), self.assertRaises(RuntimeError):
            run.reserve(self.root, 0)
        with self.assertRaises(ValueError):
            metrics.summary([])
        publish(self.root/"probe.json",{"test":True})
        key = run.finish(self.root, "complete", {"cases":24})
        with self.assertRaisesRegex(ValueError, "missing or unexpected"):
            review.verify_manifest(self.root, key)
        publish(self.root/"extra.json",{})
        with self.assertRaises(ValueError):
            review.verify_manifest(self.root, key)

    def test_abort_never_a_complete_receipt(self):
        self.root.mkdir()
        key = run.finish(self.root, "aborted", {"uncompleted":list(range(24))})
        with self.assertRaises(ValueError):
            review.verify_manifest(self.root, key)

    def test_public_rescore_entire_schema_without_inference(self):
        """Assemble tiny hand-written records. No live backend or instrument forward calls."""
        from dataclasses import asdict
        from selfedit.native import canary
        tok = TextOnly()
        raw = b"\x80\x3f" * 200
        parent = native.sha(raw)
        base = {"parameter/"+d.address(i): {"sha256":parent} for i in range(24)}
        reg = digest({k:parent for k in base})
        with patch.object(d, "SHAPE", (2,100)), patch.object(d,"VOCAB",128), \
                patch.dict(d.ANCHORS, parents=[parent]*24, registered=reg), \
                patch.object(canary, "_inventory_ok", return_value=True), \
                patch.object(d,"matrix", return_value=raw):
            plan = d.freeze(Path("unused"),"c"*64)
            root = self.root
            rel = d.confirm(plan, root, "test","review","ticket", f"{d.ACTION} {digest(plan)}")
            publish(root/"baseline.json",base)
            publish(root/"runtime.json",{"eos":[0],"vocab":128, "tokenizer_size":256})
            publish(root/"environment.json",{"synthetic":True})
            vector = np.zeros(128,dtype="<f4")
            blob = vector.tobytes()
            meta = {"top":0,"seconds":.01,"logits_sha256":native.sha(blob)}
            rows = []
            for c in plan["cases"]:
                i = c["layer"]
                path = root/f"layer-{i:02d}"
                (path/"transaction").mkdir(parents=True)
                specs = instrument.compile_inputs(tok,c)
                publish(path/"inputs.json",specs)
                child = d.child_approval(rel.owner,c)
                p = c["native"]
                publish(path/"consumed.json",{"plan":digest(plan), "child":digest(p)})
                start = {"schema":native.SCHEMA,"approval":asdict(child),"plan":p}
                anchor = publish(path/"transaction"/"started.json",start)
                events = [{"event":"requested","request":p["request"]},
                          {"event":"attempted","before":parent},{"event":"written","after":c["expected"]},
                          {"event":"observed","passed":True},{"event":"restored","sha256":parent},
                          {"event":"accepted","retained":False}]
                terminal = publish(path/"transaction"/"terminal.json",
                                   {**start,"start_sha256":anchor,"events":events,"status":"accepted"})
                publish(path/"during.json",{**base,"parameter/"+p["name"]:{"sha256":c["expected"]}})
                publish(path/"after.json",base)
                n = len(specs["behavior"]["input_ids"])
                for phase in ("clean","changed","restored"):
                    (path/f"{phase}.f32").write_bytes(blob)
                    publish(path/f"{phase}.json",{**meta,"length":n})
                scores = {}
                processed = n*3
                for k in metrics.VIEWS:
                    ids = specs[k]["input_ids"]
                    rec = {"first": instrument.first_step(vector,specs[k]["legal_ids"]),
                           "steps":[{**meta,"length":len(ids)}],
                           "generation":instrument.decode_reply(tok,[0],[0]) if k in metrics.FREE else None}
                    publish(path/f"view-{k}.json",rec)
                    scores[k] = metrics.score(c,k,rec)
                    processed += len(ids)
                row = {"layer":i,"terminal":terminal,"effect":metrics.effect(blob,blob,blob),
                       "scores":scores,"calls":9,"processed":processed,"seconds":.09,
                       "target_fixed_in_shuffle":c["permutation"][c["position"]]==c["position"],
                       "allocated":1,"reserved":2}
                publish(path/"result.json",row)
                rows.append(row)
            totals = metrics.summary(rows)
            publish(root/"summary.json",totals)
            key = run.finish(root,"complete",{"cases":24,"calls":216})
            self.assertEqual(review.public_audit(root,key,digest(plan)),totals)
            self.assertEqual(review.reconstruct(root,plan,rel,Path("unused"),tok),totals)
            self.assertEqual(totals["effects"],{"no_logit_effect":24})
            self.assertEqual(totals["views"]["truth"]["invalid"],24)
            bad = root/"layer-23"/"result.json"
            bad.chmod(0o600)
            bad.write_text("{}")
            with self.assertRaises(ValueError):
                review.public_audit(root,key,digest(plan))
