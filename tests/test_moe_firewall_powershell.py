"""Run the actual helper script in Windows PowerShell with in-memory cmdlets.

No NetSecurity module, firewall mutation, network traffic or ML is involved.
The typed mock parameters reproduce PowerShell's real argument binding.
"""
import json
import os
import subprocess
import unittest

from benchmarks.local_moe import (
    FIREWALL_SCRIPT, POWERSHELL, expected_rules, validate_snapshot,
)


MOCK_CMDLETS = r'''
$script:mockRules = @{}
$script:newCalls = 0
function Import-Module {
    [CmdletBinding()] param([string]$Name)
    if ($Name -ne 'NetSecurity') { throw 'Unexpected module import in test' }
}
function Get-NetFirewallProfile {
    [CmdletBinding()] param([string]$PolicyStore)
    foreach ($n in @('Domain','Private','Public')) {
        [pscustomobject]@{Name=$n;Enabled='True';AllowLocalFirewallRules='NotConfigured'}
    }
}
function Get-NetFirewallRule {
    [CmdletBinding()] param([string]$PolicyStore,[string[]]$Name)
    foreach ($n in $Name) { if ($script:mockRules.ContainsKey($n)) { $script:mockRules[$n] } }
}
function New-NetFirewallRule {
    [CmdletBinding()] param(
        [string]$PolicyStore,[string]$Name,[string]$DisplayName,[string]$Group,
        [string]$Direction,[string]$Action,[string]$Enabled,[string]$Profile,
        [string]$Program,[string]$Protocol,[string]$LocalAddress,[string]$RemoteAddress
    )
    if ($script:mockRules.ContainsKey($Name)) { throw 'Duplicate rule creation' }
    $script:newCalls++
    $script:mockRules[$Name] = [pscustomobject]@{
        Name=$Name;Group=$Group;Direction=$Direction;Action=$Action;
        Enabled=$Enabled;Profile=$Profile;Program=$Program;Protocol=$Protocol;
        LocalAddress=$LocalAddress;RemoteAddress=$RemoteAddress
    }
}
function Get-NetFirewallApplicationFilter {
    [CmdletBinding()] param([Parameter(ValueFromPipeline=$true)]$InputObject)
    process { [pscustomobject]@{Program=$InputObject.Program} }
}
function Get-NetFirewallAddressFilter {
    [CmdletBinding()] param([Parameter(ValueFromPipeline=$true)]$InputObject)
    process { [pscustomobject]@{LocalAddress=$InputObject.LocalAddress;RemoteAddress=$InputObject.RemoteAddress} }
}
function Get-NetFirewallPortFilter {
    [CmdletBinding()] param([Parameter(ValueFromPipeline=$true)]$InputObject)
    process { [pscustomobject]@{Protocol=$InputObject.Protocol;LocalPort='Any';RemotePort='Any'} }
}
function Get-NetFirewallInterfaceFilter {
    [CmdletBinding()] param([Parameter(ValueFromPipeline=$true)]$InputObject)
    process { [pscustomobject]@{InterfaceAlias='Any'} }
}
function Get-NetFirewallInterfaceTypeFilter {
    [CmdletBinding()] param([Parameter(ValueFromPipeline=$true)]$InputObject)
    process { [pscustomobject]@{InterfaceType='Any'} }
}
'''


@unittest.skipUnless(os.name == 'nt' and POWERSHELL.is_file(), 'Windows PowerShell required')
class FirewallPowerShellTests(unittest.TestCase):
    def run_script(self, specs=None, suffix='', prefix=MOCK_CMDLETS):
        env = os.environ.copy()
        env.update(HDC_MOE_RULE_SPECS=json.dumps(expected_rules() if specs is None else specs),
                   HDC_MOE_FIREWALL_ACTION='install', HDC_MOE_REQUIRE_DISCONNECTED='0')
        return subprocess.run(
            [str(POWERSHELL), '-NoProfile', '-NonInteractive', '-Command',
             prefix + '\n' + FIREWALL_SCRIPT + '\n' + suffix],
            env=env, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=20,
        )

    def test_four_rules_bind_individually_and_snapshot_is_valid(self):
        result = self.run_script(suffix="if ($script:newCalls -ne 4) { throw 'Expected four distinct creations' }")
        self.assertEqual(result.returncode, 0, result.stderr)
        snapshot = json.loads(result.stdout.lstrip('\ufeff'))
        validate_snapshot(snapshot, disconnected=False)
        self.assertEqual(len(snapshot['rules']), 4)
        self.assertEqual({r['name'] for r in snapshot['rules']}, {r['name'] for r in expected_rules()})

    def test_existing_rules_are_kept_without_recreation(self):
        seed = r'''
foreach ($s in (ConvertFrom-Json -InputObject $env:HDC_MOE_RULE_SPECS)) {
    New-NetFirewallRule -Name $s.name -Group $s.group -Program $s.program -Direction Outbound -Action Block -Enabled True -Profile Any -Protocol Any -LocalAddress Any -RemoteAddress Any
}
$script:newCalls = 0
'''
        result = self.run_script(prefix=MOCK_CMDLETS + seed,
            suffix="if ($script:newCalls -ne 0) { throw 'Existing rules must be preserved' }")
        self.assertEqual(result.returncode, 0, result.stderr)
        validate_snapshot(json.loads(result.stdout.lstrip('\ufeff')), disconnected=False)

    def test_array_rule_name_is_rejected_before_loading_netsecurity(self):
        specs = expected_rules()
        specs[0]['name'] = ['unexpected', 'array']
        result = self.run_script(specs=specs, prefix=r'''
function Import-Module { throw 'NetSecurity must not be accessed for malformed input' }
''')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Rule fields must be nonempty scalar strings', result.stderr)


if __name__ == '__main__':
    unittest.main()
