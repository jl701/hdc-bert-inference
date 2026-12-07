import unittest
from benchmarks.measure_moe import make_case,case_name,choose_confirmation,h2_decision


class MeasurementTests(unittest.TestCase):
    def test_fast_incorrect_backend_cannot_be_selected(self):
        rows=[];quality={}
        for pad in ["compute_all","valid_only"]:
            for variant,backend in [("D1","loop"),("N1","loop"),("A","loop"),("A","packed_loop"),("A","bmm"),("A","grouped")]:
                case=make_case(variant,backend,pad);name=case_name(case)
                value=10 if pad=="compute_all" else 8
                if backend=="grouped":value=.1
                if backend=="packed_loop":value-=1
                quality[name]={"eligible":backend!="grouped"}
                rows.extend({"case_id":name,"batch_size":b,"p50_ms_mean":value} for b in [1,32])
        selection=choose_confirmation({"aggregate":rows},quality)
        self.assertEqual(selection["best_moe"]["backend"],"packed_loop")
        self.assertEqual(selection["same_padding_policy"],"valid_only")
        self.assertTrue(all(c["pad_policy"]=="valid_only" for c in selection["cases"]))
        self.assertEqual(len(selection["cases"]),4)

    def decision_fixture(self,ratio=.9,tail=1.,valid=True):
        d=make_case("D1");m=make_case("A");rows=[];aggregate=[]
        for b in [1,8,32]:
            for c in [d,m]:
                is_moe=c["variant"]=="A"
                aggregate.append({"case_id":case_name(c),"batch_size":b,
                    "p50_ms_by_repeat":[10*ratio if is_moe else 10]*5,
                    "throughput_texts_per_second_by_repeat":[100/ratio if is_moe else 100]*5,
                    "p95_ms_mean":12*tail if is_moe else 12,"p99_ms_mean":15*tail if is_moe else 15})
            rows.append({"case_id":case_name(m),"batch_size":b,"correctness":{"same_semantics_eligible":valid}})
        return h2_decision({"aggregate":aggregate,"rows":rows},{"cases":[d,m],"best_moe":m})

    def test_speed_without_tail_or_correctness_is_not_h2_success(self):
        self.assertTrue(self.decision_fixture()["h2_supported_in_this_run"])
        self.assertFalse(self.decision_fixture(tail=1.06)["h2_supported_in_this_run"])
        self.assertFalse(self.decision_fixture(valid=False)["h2_supported_in_this_run"])
        self.assertFalse(self.decision_fixture(ratio=.99)["h2_supported_in_this_run"])

    def test_incomplete_correctness_evidence_does_not_pass(self):
        # Missing correctness must fail closed, not vacuously pass all([]).
        d=make_case("D1");m=make_case("A")
        summary={"aggregate":[],"rows":[]}
        for b in [1,8,32]:
            for c,value in [(d,10.),(m,5.)]:
                summary["aggregate"].append({"case_id":case_name(c),"batch_size":b,
                    "p50_ms_by_repeat":[value]*5,"throughput_texts_per_second_by_repeat":[100/value]*5,
                    "p95_ms_mean":value,"p99_ms_mean":value})
        self.assertFalse(h2_decision(summary,{"cases":[d,m],"best_moe":m})["h2_supported_in_this_run"])


if __name__=="__main__":unittest.main()
