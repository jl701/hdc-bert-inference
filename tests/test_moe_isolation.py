"""New isolation checks only; no ML, CUDA, network probes or firewall mutations."""
import sys
import unittest
from unittest.mock import patch
from benchmarks.local_moe import validate_snapshot,expected_rules,validate_disconnected_network,firewall_evidence,InspectionUnavailableError
from benchmarks import run_offline


def protected_snapshot():
    return {"profiles":[{"name":n,"enabled":"True","allow_local_rules":"NotConfigured"} for n in ["Domain","Private","Public"]],
        "rules":[dict(s,enabled="True",direction="Outbound",action="Block",profile="Any",protocol="Any",interface_type="Any",
            local_address=["Any"],remote_address=["Any"],local_port=["Any"],remote_port=["Any"],interface_alias=["Any"]) for s in expected_rules()],
        "physical_adapter_count":2,"up_physical_adapters":[],"default_routes":[]}


class IsolationTests(unittest.TestCase):
    def test_exact_rules_and_disconnected_host_accepted(self):
        snapshot=protected_snapshot()
        self.assertIs(validate_snapshot(snapshot),snapshot)

    def test_missing_base_interpreter_rule_rejected(self):
        snapshot=protected_snapshot();snapshot["rules"]=snapshot["rules"][:2]
        with self.assertRaisesRegex(RuntimeError,"Missing"):validate_snapshot(snapshot)

    def test_narrow_or_disabled_firewall_rule_rejected(self):
        for key,value in [("remote_address",["LocalSubnet"]),("enabled","False"),("action","Allow"),("program","C:/other/python.exe")]:
            snapshot=protected_snapshot();snapshot["rules"][0][key]=value
            with self.assertRaises(RuntimeError):validate_snapshot(snapshot)

    def test_inactive_or_policy_ignored_firewall_rejected(self):
        for key,value in [("enabled","False"),("allow_local_rules","False")]:
            snapshot=protected_snapshot();snapshot["profiles"][0][key]=value
            with self.assertRaises(RuntimeError):validate_snapshot(snapshot)

    def test_online_or_unverifiable_host_rejected(self):
        for key,value in [("up_physical_adapters",[{"Name":"Wi-Fi"}]),("default_routes",[{"InterfaceAlias":"VPN"}]),("physical_adapter_count",0)]:
            snapshot=protected_snapshot();snapshot[key]=value
            with self.assertRaises(RuntimeError):validate_snapshot(snapshot)

    def test_flag_alone_never_bypasses_os_verification(self):
        with patch.object(sys,"argv",["run_offline","--isolated","benchmarks.train_moe","--phase","selected"]), \
             patch.object(run_offline,"configure"), \
             patch("benchmarks.local_moe.verify_isolation",side_effect=RuntimeError("OS verification failed")), \
             patch.object(run_offline.runpy,"run_module") as launch:
            with self.assertRaisesRegex(RuntimeError,"OS verification failed"):run_offline.main()
            launch.assert_not_called()

    def test_full_disconnection_includes_virtual_ip_interfaces(self):
        with self.assertRaisesRegex(RuntimeError,"WSL"):
            validate_disconnected_network({"interface_count":10,"active_ip_interfaces":[{"name":"WSL"}]})
        self.assertEqual(validate_disconnected_network({"interface_count":10,"active_ip_interfaces":[]})["active_ip_interfaces"],[])
        for value in [{},{"interface_count":0,"active_ip_interfaces":[]},{"interface_count":10}]:
            with self.assertRaises(RuntimeError):validate_disconnected_network(value)

    def test_receipt_only_handles_missing_read_permission_not_invalid_policy(self):
        with patch("benchmarks.local_moe.firewall",side_effect=RuntimeError("disabled rule")), \
             patch("benchmarks.local_moe.administrator_firewall_receipt") as receipt:
            with self.assertRaisesRegex(RuntimeError,"disabled rule"):firewall_evidence()
            receipt.assert_not_called()
        with patch("benchmarks.local_moe.firewall",side_effect=InspectionUnavailableError("access denied")), \
             patch("benchmarks.local_moe.administrator_firewall_receipt",return_value={"verified":True}):
            self.assertIn("receipt",firewall_evidence())


if __name__=="__main__":unittest.main()
