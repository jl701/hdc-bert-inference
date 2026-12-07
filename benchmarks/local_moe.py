"""Local operator entry: Windows outbound blocking + verified disconnected host.

This does not allow an external endpoint or change the managed tool sandbox.
Install/remove require the local operator's administrator terminal; ML phases
must use a non-administrator terminal. No ML package is imported by this file.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/moe_agnews_20261205"
PYTHON=Path("C:/Msc_DSML/NLP/hdc-latency-20261108/.venv/Scripts/python.exe")
BASE_PYTHON=Path("C:/Users/10537/miniconda3/python.exe")
POWERSHELL=Path("C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
GROUP="HDC-MoE-20261205-Offline"
PROGRAMS={"venv-python":PYTHON,"venv-pythonw":PYTHON.with_name("pythonw.exe"),
          "base-python":BASE_PYTHON,"base-pythonw":BASE_PYTHON.with_name("pythonw.exe")}


class InspectionUnavailableError(RuntimeError):
    pass

# Static commands; program paths are JSON data, never interpolated into shell code.
FIREWALL_SCRIPT=r'''
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
# Windows PowerShell 5.1 emits a JSON array as one pipeline object. Wrapping
# that pipeline in @() nests the array and makes $s.name an array of names.
$specs = ConvertFrom-Json -InputObject $env:HDC_MOE_RULE_SPECS
if (@($specs).Count -ne 4) { throw 'Expected exactly four Python firewall rules' }
foreach ($s in $specs) {
    foreach ($field in @('name','group','program')) {
        $value = $s.$field
        if ($value -isnot [string] -or [string]::IsNullOrWhiteSpace($value)) {
            throw 'Rule fields must be nonempty scalar strings'
        }
    }
}
Import-Module NetSecurity -ErrorAction Stop
$action = $env:HDC_MOE_FIREWALL_ACTION
$profiles = @(Get-NetFirewallProfile -PolicyStore ActiveStore -ErrorAction Stop)
if ($action -eq 'install') {
    foreach ($s in $specs) {
        if (-not (Test-Path -LiteralPath $s.program -PathType Leaf)) { throw 'Python executable absent' }
        $existing = @(Get-NetFirewallRule -PolicyStore PersistentStore -Name $s.name -ErrorAction SilentlyContinue)
        if ($existing.Count -eq 0) {
            New-NetFirewallRule -PolicyStore PersistentStore -Name $s.name -DisplayName $s.name -Group $s.group -Direction Outbound -Action Block -Enabled True -Profile Any -Program $s.program -Protocol Any -LocalAddress Any -RemoteAddress Any -ErrorAction Stop | Out-Null
        }
    }
}
if ($action -eq 'remove') {
    foreach ($s in $specs) {
        $rule = @(Get-NetFirewallRule -PolicyStore PersistentStore -Name $s.name -ErrorAction SilentlyContinue)
        if ($rule.Count -eq 0) { continue }
        $app = @($rule | Get-NetFirewallApplicationFilter -ErrorAction Stop)
        if ($rule.Count -ne 1 -or $app.Count -ne 1 -or $rule[0].Group -ne $s.group -or $app[0].Program -ine $s.program) { throw 'Rule ownership/path mismatch; nothing removed for this rule' }
        $rule | Remove-NetFirewallRule -ErrorAction Stop
    }
    @{ removed_group = 'HDC-MoE-20261205-Offline' } | ConvertTo-Json -Compress
    exit
}
$rules = @()
foreach ($s in $specs) {
    $r = @(Get-NetFirewallRule -PolicyStore ActiveStore -Name $s.name -ErrorAction Stop)
    if ($r.Count -ne 1) { throw 'Expected one effective firewall rule per executable' }
    $a = @($r | Get-NetFirewallApplicationFilter -ErrorAction Stop)
    $address = @($r | Get-NetFirewallAddressFilter -ErrorAction Stop)
    $port = @($r | Get-NetFirewallPortFilter -ErrorAction Stop)
    $iface = @($r | Get-NetFirewallInterfaceFilter -ErrorAction Stop)
    $ifaceType = @($r | Get-NetFirewallInterfaceTypeFilter -ErrorAction Stop)
    $rules += [ordered]@{name=$r[0].Name;group=$r[0].Group;enabled=[string]$r[0].Enabled;direction=[string]$r[0].Direction;action=[string]$r[0].Action;profile=[string]$r[0].Profile;program=$a[0].Program;local_address=@($address[0].LocalAddress);remote_address=@($address[0].RemoteAddress);protocol=[string]$port[0].Protocol;local_port=@($port[0].LocalPort);remote_port=@($port[0].RemotePort);interface_alias=@($iface[0].InterfaceAlias);interface_type=[string]$ifaceType[0].InterfaceType}
}
$snapshot = [ordered]@{profiles=@($profiles | ForEach-Object { @{name=$_.Name;enabled=[string]$_.Enabled;allow_local_rules=[string]$_.AllowLocalFirewallRules} });rules=$rules}
if ($env:HDC_MOE_REQUIRE_DISCONNECTED -eq '1') {
    Import-Module NetAdapter -ErrorAction Stop
    Import-Module NetTCPIP -ErrorAction Stop
    $physical = @(Get-NetAdapter -Physical -IncludeHidden -ErrorAction Stop)
    $up = @($physical | Where-Object { [string]$_.Status -eq 'Up' })
    $routes = @(Get-NetRoute -PolicyStore ActiveStore -ErrorAction Stop | Where-Object { $_.DestinationPrefix -eq '0.0.0.0/0' -or $_.DestinationPrefix -eq '::/0' })
    $snapshot.physical_adapter_count = $physical.Count
    $snapshot.up_physical_adapters = @($up | Select-Object Name,InterfaceDescription,Status)
    $snapshot.default_routes = @($routes | Select-Object DestinationPrefix,InterfaceAlias,InterfaceIndex)
}
$snapshot | ConvertTo-Json -Depth 7 -Compress
'''

# The .NET read-only IP-interface API works without NetSecurity/CIM privileges.
NETWORK_SCRIPT=r'''
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$all = @([System.Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces())
$active = @()
foreach ($nic in $all) {
    if ($nic.OperationalStatus -ne [System.Net.NetworkInformation.OperationalStatus]::Up -or $nic.NetworkInterfaceType -eq [System.Net.NetworkInformation.NetworkInterfaceType]::Loopback) { continue }
    $ip = $nic.GetIPProperties()
    if ($ip.UnicastAddresses.Count -gt 0) {
        $active += @{name=$nic.Name;type=[string]$nic.NetworkInterfaceType;unicast_address_count=$ip.UnicastAddresses.Count;gateway_count=$ip.GatewayAddresses.Count}
    }
}
@{interface_count=$all.Count;active_ip_interfaces=@($active)} | ConvertTo-Json -Depth 4 -Compress
'''


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def record(label,value):
    folder=OUT/"manual_isolation";folder.mkdir(exist_ok=True)
    target=folder/(stamp()+"_"+label+".json")
    target.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    return str(target)


def is_admin():
    return bool(ctypes.windll.shell32.IsUserAnAdmin()) if os.name=="nt" else False


def expected_rules():
    return [{"name":"HdcMoeOffline-20261205-"+key,"group":GROUP,"program":str(path)} for key,path in PROGRAMS.items()]


def validate_snapshot(snapshot,disconnected=True):
    profiles=snapshot.get("profiles",[])
    if {p.get("name") for p in profiles}!={"Domain","Private","Public"} or any(p["enabled"].lower()!="true" or p["allow_local_rules"].lower()=="false" for p in profiles):
        raise RuntimeError("All three firewall profiles must be enabled and accept local block rules")
    observed={r["name"]:r for r in snapshot.get("rules",[])}
    for spec in expected_rules():
        r=observed.get(spec["name"])
        if r is None:raise RuntimeError("Missing effective Python outbound block rule")
        expected={"group":GROUP,"enabled":"True","direction":"Outbound","action":"Block","profile":"Any",
                  "protocol":"Any","interface_type":"Any"}
        if any(str(r.get(k)).lower()!=v.lower() for k,v in expected.items()):
            raise RuntimeError("Effective block rule has unexpected restrictions or state")
        if os.path.normcase(r["program"])!=os.path.normcase(spec["program"]):
            raise RuntimeError("Effective firewall program path mismatch")
        for k in ["local_address","remote_address","local_port","remote_port","interface_alias"]:
            if r.get(k)!=["Any"]:raise RuntimeError("Rule does not cover all addresses, ports and interfaces")
    if disconnected:
        if snapshot.get("physical_adapter_count",0)<1:
            raise RuntimeError("Cannot prove physical network state on this host")
        if snapshot.get("up_physical_adapters") or snapshot.get("default_routes"):
            raise RuntimeError("Disconnect Wi-Fi/Ethernet and stop VPN/tunnel default routes before starting ML")
    return snapshot


def firewall(action="verify",disconnected=False):
    if os.name!="nt" or not POWERSHELL.is_file():raise RuntimeError("This isolation helper requires local Windows")
    if action in {"install","remove"} and not is_admin():raise RuntimeError("Use a local administrator PowerShell for firewall setup/removal only")
    env=os.environ.copy();env.update({"HDC_MOE_RULE_SPECS":json.dumps(expected_rules()),
        "HDC_MOE_FIREWALL_ACTION":action,"HDC_MOE_REQUIRE_DISCONNECTED":"1" if disconnected else "0"})
    result=subprocess.run([str(POWERSHELL),"-NoProfile","-NonInteractive","-Command",FIREWALL_SCRIPT],
        env=env,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=45)
    if result.returncode:
        message=result.stderr.strip()[:1800]
        unavailable=any(x in message.lower() for x in ["access is denied","access denied","accessdenied",
            "access to a cim resource", "unauthorizedaccess", "0x80070005", "拒绝访问"])
        error=InspectionUnavailableError if action=="verify" and unavailable else RuntimeError
        raise error("Cannot verify/configure system isolation; no ML started. "+message)
    snapshot=json.loads(result.stdout.lstrip("\ufeff"))
    if action!="remove":validate_snapshot(snapshot,disconnected)
    return snapshot


def network_snapshot():
    result=subprocess.run([str(POWERSHELL),"-NoProfile","-NonInteractive","-Command",NETWORK_SCRIPT],
        capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=15)
    if result.returncode:raise RuntimeError("Cannot inspect IP interfaces; no ML started. "+result.stderr.strip()[:1000])
    return json.loads(result.stdout.lstrip("\ufeff"))


def validate_disconnected_network(snapshot):
    if snapshot.get("interface_count",0)<1:raise RuntimeError("IP-interface inventory unavailable")
    if "active_ip_interfaces" not in snapshot:raise RuntimeError("IP-interface state missing")
    if snapshot["active_ip_interfaces"]:
        names=[x["name"] for x in snapshot["active_ip_interfaces"]]
        raise RuntimeError("Disconnect every addressed IP interface before ML, including VPN/WSL: "+", ".join(names))
    return snapshot


def administrator_firewall_receipt():
    receipts=sorted((OUT/"manual_isolation").glob("*_installed.json"))
    if not receipts:raise RuntimeError("No verified administrator firewall installation receipt")
    receipt=read(receipts[-1]);when=datetime.fromisoformat(receipt["installed_at"])
    age=(datetime.now(timezone.utc)-when).total_seconds()
    if not 0<=age<=12*3600:raise RuntimeError("Firewall setup receipt expired; verify again in an administrator terminal")
    validate_snapshot(receipt["snapshot"],disconnected=False)
    return {"path":str(receipts[-1]),"installed_at":receipt["installed_at"],"snapshot":receipt["snapshot"]}


def firewall_evidence():
    try:
        return {"mode":"live_firewall_read","snapshot":firewall("verify",disconnected=False)}
    except (InspectionUnavailableError,subprocess.TimeoutExpired) as exc:
        return {"mode":"administrator_receipt_with_full_network_disconnection",
            "live_read_error":str(exc),"receipt":administrator_firewall_receipt()}


def verify_isolation():
    if is_admin():raise RuntimeError("Run model training from a normal, non-administrator PowerShell")
    native=ctypes.create_unicode_buffer(32768)
    ctypes.windll.kernel32.GetModuleFileNameW(None,native,len(native))
    if Path(sys.executable).resolve()!=PYTHON.resolve() or Path(native.value).resolve()!=BASE_PYTHON.resolve():
        raise RuntimeError("Unexpected Python executable; do not run under an unprotected interpreter")
    # Whole-host disconnection is mandatory, independently of firewall state.
    network=validate_disconnected_network(network_snapshot())
    # Normal users may lack NetSecurity read permission. An administrator
    # receipt is acceptable only alongside independently verified disconnection.
    # A known invalid/disabled firewall configuration never uses this fallback.
    snapshot=firewall_evidence()
    network=validate_disconnected_network(network_snapshot())
    proof={"time":datetime.now(timezone.utc).isoformat(),"pid":os.getpid(),"python":sys.executable,
        "native_image":native.value,"firewall":snapshot,"network":network,
        "scope":"all addressed non-loopback interfaces disconnected; firewall read or recent admin receipt; keep disconnected until child exits",
        "original_pause_marker_preserved":(OUT/"execution_blocked.json").exists()}
    proof["receipt"]=record("verified",proof)
    return proof


def preflight():
    import importlib.metadata as metadata
    expected_versions={"torch":"2.10.0+cu128","transformers":"4.57.6","huggingface_hub":"0.36.0"}
    if any(metadata.version(k)!=v for k,v in expected_versions.items()):raise RuntimeError("ML package version changed; inspect before resuming")
    cfg=read(ROOT/"configs/moe_agnews_20261205.json");manifest=read(OUT/"manifest.json")
    if manifest["config"]!=cfg:raise RuntimeError("Approved experiment configuration changed")
    for path,digest in manifest["sources"].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=digest:raise RuntimeError("Approved training source changed: "+path)
    if (OUT/"gpu_job_active.json").exists():raise RuntimeError("GPU job marker exists; inspect process and budget before any recovery")
    budget=read(OUT/"gpu_budget.json")
    if budget["charged_seconds"]>=cfg["gpu_budget_seconds"]:raise RuntimeError("GPU budget exhausted")
    assets=[OUT/x for x in ["prepared_moe.pt","prepared_narrow.pt","teacher_train_logits.pt","indices.json","conversion.json","pilot_gate.json"]]
    source=Path(cfg["source_run"]);assets += [source/"stage1_best.pt",source/"data.pt"]
    model_path=Path(read(source/"config_resolved.json")["model_name"]);assets.append(model_path/"config.json")
    if any(not p.is_file() for p in assets):raise RuntimeError("A required local asset is absent; no downloads will be attempted")
    pinned=ROOT/"docs/moe_local_asset_manifest_20261206.json"
    if not pinned.is_file():raise RuntimeError("Local asset identity manifest absent")
    for item in read(pinned)["files"]:
        path=Path(item["path"])
        with path.open("rb") as stream:digest=hashlib.file_digest(stream,"sha256").hexdigest()
        if digest!=item["sha256"]:raise RuntimeError("Local asset checksum changed: "+str(path))
    if not read(OUT/"pilot_gate.json")["moe_promoted"]:raise RuntimeError("Pilot promotion gate is false")
    return {"remaining_gpu_seconds":cfg["gpu_budget_seconds"]-budget["charged_seconds"],"assets_present":len(assets),
        "training_identity_unchanged":True,"phases":"D1/N1/A each 3 epochs; same prepared initializations and validation-only selection"}


def run_phase(module,args):
    preflight();verify_isolation()
    command=[str(PYTHON),"-X","utf8","-u","-m","benchmarks.run_offline","--isolated",module,*args]
    print("Starting local isolated phase:",module," ".join(args),flush=True)
    result=subprocess.run(command,cwd=ROOT)
    record("phase_end",{"module":module,"arguments":args,"returncode":result.returncode,
                        "budget":read(OUT/"gpu_budget.json")})
    if result.returncode:raise RuntimeError("Phase failed; preserved logs/checkpoints. Do not blindly rerun or remove job markers")


def main():
    p=argparse.ArgumentParser();p.add_argument("action",choices=["preflight","install-firewall","inspect-network","verify-isolation","remove-firewall","train","benchmark","all"])
    args=p.parse_args()
    if args.action=="preflight":print(json.dumps(preflight(),indent=2));return
    if args.action=="inspect-network":print(json.dumps(network_snapshot(),indent=2));return
    if args.action=="install-firewall":
        result=firewall("install");receipt={"installed_at":datetime.now(timezone.utc).isoformat(),"snapshot":result}
        print("Installed/verified Python outbound block rules. Receipt:",record("installed",receipt));return
    if args.action=="remove-firewall":
        if (OUT/"gpu_job_active.json").exists():raise RuntimeError("Active/stale GPU marker: inspect before removing network protection")
        result=firewall("remove");print("Removed only the project's four rules. Receipt:",record("removed",result));return
    if args.action=="verify-isolation":print(json.dumps(verify_isolation(),indent=2));return
    print(json.dumps(preflight(),indent=2),flush=True)
    if args.action in {"train","all"}:
        run_phase("benchmarks.train_moe",["--config","configs/moe_agnews_20261205.json","--phase","selected"])
    if args.action in {"benchmark","all"}:
        if not read(OUT/"selected_summary.json")["moe_quality_goal_met"]:raise RuntimeError("Formal MoE quality gate failed; performance expansion paused")
        for phase in ["screen","confirmation","sensitivity"]:
            run_phase("benchmarks.measure_moe",["--config","configs/moe_agnews_20261205.json","--phase",phase])
    print("Requested phases finished. All child ML processes exited; you may reconnect the network. Keep firewall rules until explicitly removed.",flush=True)


if __name__=="__main__":main()
