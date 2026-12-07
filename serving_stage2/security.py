"""Limit the HTTP front end to explicit loopback addresses before dependencies load."""
import ipaddress
import os
import sys


def is_loopback(host):
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="strict")
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except (ValueError, TypeError):
        return False


def configure_local_frontend():
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE",
                 "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        os.environ[name] = "1"
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    def audit(event, args):
        if event in {"socket.connect", "socket.bind", "socket.sendto"}:
            address = args[-1]
            if not isinstance(address, tuple) or not is_loopback(address[0]):
                raise PermissionError("HTTP front end only permits loopback sockets")
        elif event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex"}:
            if not is_loopback(args[0]):
                raise PermissionError("HTTP front end only permits loopback name resolution")

    sys.addaudithook(audit)
