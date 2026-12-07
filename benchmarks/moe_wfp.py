"""Windows WFP binding for one fixed, project-owned Python executable.

No network connections, drivers, global firewall changes, allow rules or proxy
changes. Administrative install/remove is explicit; import has no side effects.
Constants/layouts follow Microsoft's Windows SDK fwpmu.h/fwpmtypes.h/fwptypes.h.
"""
import ctypes as C
import json
import os
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / 'outputs/moe_agnews_20261205/process_runtime/python.exe'
LABEL = 'HDC MoE 20261205 dedicated Python network block'
NS = uuid.uuid5(uuid.NAMESPACE_URL, 'urn:hdc-moe:20261205:process-network-isolation')
SUBLAYER_KEY = str(uuid.uuid5(NS, str(PROGRAM).lower() + ':sublayer'))
LAYERS = {
    'ipv4': 'c38d57d1-05a7-4c33-904f-7fbceee60e82',
    'ipv6': '4a72393b-319f-44bc-84c3-ba54dcb3b6b4',
    'bind_ipv4': '1247d66d-0b60-4a15-8d44-7155d0f53a0c',
    'bind_ipv6': '55a650e1-5f0a-4eca-a653-88f53b26aa8c',
}
APP_ID = 'd78e1e87-8644-4ea5-9437-d809ecefc971'
FILTER_KEYS = {family: str(uuid.uuid5(NS, str(PROGRAM).lower() + ':' + family)) for family in LAYERS}
BLOCK = 0x1001
PERSISTENT_CLEAR = 0x00000009
NOT_FOUND_FILTER = 0x80320003
NOT_FOUND_SUBLAYER = 0x80320007


class GUID(C.Structure):
    _fields_ = [('a', C.c_uint32), ('b', C.c_uint16), ('c', C.c_uint16), ('d', C.c_ubyte * 8)]

    @classmethod
    def from_text(cls, value):
        return cls.from_buffer_copy(uuid.UUID(value).bytes_le)

    def text(self):
        return str(uuid.UUID(bytes_le=bytes(self)))


class Blob(C.Structure):
    _fields_ = [('size', C.c_uint32), ('data', C.POINTER(C.c_ubyte))]


class Display(C.Structure):
    _fields_ = [('name', C.c_wchar_p), ('description', C.c_wchar_p)]


class ValueUnion(C.Union):
    _fields_ = [('uint8', C.c_uint8), ('uint32', C.c_uint32), ('pointer', C.c_void_p), ('blob', C.POINTER(Blob))]


class Value(C.Structure):
    _fields_ = [('type', C.c_uint32), ('value', ValueUnion)]


class Condition(C.Structure):
    _fields_ = [('field', GUID), ('match', C.c_uint32), ('value', Value)]


class Action(C.Structure):
    _fields_ = [('type', C.c_uint32), ('key', GUID)]


class Context(C.Union):
    _fields_ = [('raw', C.c_uint64), ('key', GUID)]


class Filter(C.Structure):
    _fields_ = [('key', GUID), ('display', Display), ('flags', C.c_uint32),
                ('provider', C.POINTER(GUID)), ('provider_data', Blob),
                ('layer', GUID), ('sublayer', GUID), ('weight', Value),
                ('condition_count', C.c_uint32), ('conditions', C.POINTER(Condition)),
                ('action', Action), ('context', Context), ('reserved', C.POINTER(GUID)),
                ('id', C.c_uint64), ('effective_weight', Value)]


class Sublayer(C.Structure):
    _fields_ = [('key', GUID), ('display', Display), ('flags', C.c_uint32),
                ('provider', C.POINTER(GUID)), ('provider_data', Blob), ('weight', C.c_uint16)]


class WfpError(RuntimeError):
    def __init__(self, operation, code):
        self.code = code
        super().__init__(f'{operation} failed: Windows error {code} (0x{code:08x})')


def checked(operation, code):
    if code:
        raise WfpError(operation, code)


def blob_bytes(blob):
    if not blob.data or not 2 <= blob.size <= 65536:
        raise RuntimeError('Invalid application identity blob')
    return C.string_at(blob.data, blob.size)


def make_filter(family, app_id):
    if family not in LAYERS or not app_id:
        raise ValueError('A fixed family and exact application identity are mandatory')
    storage = (C.c_ubyte * len(app_id)).from_buffer_copy(app_id)
    blob = Blob(len(app_id), storage)
    conditions = (Condition * 1)()
    conditions[0].field = GUID.from_text(APP_ID)
    conditions[0].match = 0  # FWP_MATCH_EQUAL
    conditions[0].value.type = 12  # FWP_BYTE_BLOB_TYPE
    conditions[0].value.value.blob = C.pointer(blob)
    item = Filter()
    item.key = GUID.from_text(FILTER_KEYS[family])
    item.display = Display(LABEL + ' ' + family, str(PROGRAM))
    item.flags = PERSISTENT_CLEAR
    item.layer = GUID.from_text(LAYERS[family])
    item.sublayer = GUID.from_text(SUBLAYER_KEY)
    item.weight.type = 1  # FWP_UINT8: priority range 0..15
    item.weight.value.uint8 = 15
    item.condition_count = 1
    item.conditions = conditions
    item.action.type = BLOCK
    item._keepalive = (storage, blob, conditions)
    return item


def describe_filter(item):
    if item.condition_count != 1 or not item.conditions:
        raise RuntimeError('Refuse a rule without exactly one application condition')
    condition = item.conditions[0]
    if condition.value.type != 12 or not condition.value.value.blob:
        raise RuntimeError('Expected an application identity blob')
    return {'key': item.key.text(), 'name': item.display.name,
            'description': item.display.description, 'flags': item.flags,
            'layer': item.layer.text(), 'sublayer': item.sublayer.text(),
            'action': item.action.type, 'provider_present': bool(item.provider),
            'condition_field': condition.field.text(), 'condition_match': condition.match,
            'app_id_hex': blob_bytes(condition.value.value.blob.contents).hex()}


def validate_filter(snapshot, family, app_id):
    expected = {'key': FILTER_KEYS[family], 'name': LABEL + ' ' + family,
                'description': str(PROGRAM),
                'layer': LAYERS[family], 'sublayer': SUBLAYER_KEY, 'action': BLOCK,
                'provider_present': False, 'condition_field': APP_ID,
                'condition_match': 0, 'app_id_hex': app_id.hex()}
    differences = {k: {'expected': v, 'actual': snapshot.get(k)}
                   for k, v in expected.items() if snapshot.get(k) != v}
    if differences:
        raise RuntimeError('Project WFP filter mismatch: ' + json.dumps(differences))
    flags = snapshot.get('flags', 0)
    if flags & PERSISTENT_CLEAR != PERSISTENT_CLEAR or flags & ~(PERSISTENT_CLEAR | 0x40):
        raise RuntimeError('Project WFP filter is disabled or has unexpected flags')
    return snapshot


def make_sublayer():
    item = Sublayer()
    item.key = GUID.from_text(SUBLAYER_KEY)
    item.display = Display(LABEL, str(PROGRAM))
    item.flags = 1
    item.weight = 65535
    return item


def describe_sublayer(item):
    return {'key': item.key.text(), 'name': item.display.name,
            'description': item.display.description, 'flags': item.flags,
            'weight': item.weight, 'provider_present': bool(item.provider)}


def validate_sublayer(snapshot):
    expected = {'key': SUBLAYER_KEY, 'name': LABEL, 'description': str(PROGRAM),
                'flags': 1, 'provider_present': False}
    differences = {k: {'expected': v, 'actual': snapshot.get(k)}
                   for k, v in expected.items() if snapshot.get(k) != v}
    if differences:
        raise RuntimeError('Project WFP sublayer ownership mismatch: ' + json.dumps(differences))
    # BFE assigns the closest available sublayer weight. It is priority metadata,
    # not identity; exact program/action/flags and native denial remain mandatory.
    # Microsoft: https://learn.microsoft.com/windows/win32/fwp/installing-a-provider
    if type(snapshot.get('weight')) is not int or not 0 <= snapshot['weight'] <= 65535:
        raise RuntimeError('Invalid native sublayer weight: ' + repr(snapshot.get('weight')))
    return snapshot


class Engine:
    def __init__(self):
        if os.name != 'nt' or C.sizeof(C.c_void_p) != 8:
            raise RuntimeError('Only the existing 64-bit Windows runtime is supported')
        if (C.sizeof(Filter), C.sizeof(Condition), C.sizeof(Sublayer)) != (200, 40, 72):
            raise RuntimeError('Unexpected WFP ABI layout; no system changes permitted')
        self.dll = C.WinDLL('C:/Windows/System32/fwpuclnt.dll', use_last_error=True)
        H = C.c_void_p
        P = C.POINTER
        signatures = {
            'FwpmEngineOpen0': [C.c_wchar_p, C.c_uint32, H, H, P(H)],
            'FwpmEngineClose0': [H],
            'FwpmGetAppIdFromFileName0': [C.c_wchar_p, P(P(Blob))],
            'FwpmFreeMemory0': [P(H)],
            'FwpmTransactionBegin0': [H, C.c_uint32],
            'FwpmTransactionCommit0': [H], 'FwpmTransactionAbort0': [H],
            'FwpmFilterAdd0': [H, P(Filter), H, P(C.c_uint64)],
            'FwpmFilterGetByKey0': [H, P(GUID), P(P(Filter))],
            'FwpmFilterDeleteByKey0': [H, P(GUID)],
            'FwpmSubLayerAdd0': [H, P(Sublayer), H],
            'FwpmSubLayerGetByKey0': [H, P(GUID), P(P(Sublayer))],
            'FwpmSubLayerDeleteByKey0': [H, P(GUID)],
        }
        for name, args in signatures.items():
            fn = getattr(self.dll, name)
            fn.argtypes = args
            fn.restype = None if name == 'FwpmFreeMemory0' else C.c_uint32
        self.handle = H()

    def __enter__(self):
        checked('FwpmEngineOpen0', self.dll.FwpmEngineOpen0(None, 10, None, None, C.byref(self.handle)))
        return self

    def __exit__(self, *exc):
        if self.handle:
            self.dll.FwpmEngineClose0(self.handle)
            self.handle = C.c_void_p()

    def free(self, pointer):
        address = C.cast(pointer, C.c_void_p)
        self.dll.FwpmFreeMemory0(C.byref(address))

    def app_id(self):
        pointer = C.POINTER(Blob)()
        checked('FwpmGetAppIdFromFileName0', self.dll.FwpmGetAppIdFromFileName0(str(PROGRAM), C.byref(pointer)))
        try:
            return blob_bytes(pointer.contents)
        finally:
            self.free(pointer)

    def get_filter(self, family):
        pointer = C.POINTER(Filter)()
        key = GUID.from_text(FILTER_KEYS[family])
        status = self.dll.FwpmFilterGetByKey0(self.handle, C.byref(key), C.byref(pointer))
        if status == NOT_FOUND_FILTER:
            return None
        checked('FwpmFilterGetByKey0', status)
        try:
            return describe_filter(pointer.contents)
        finally:
            self.free(pointer)

    def get_sublayer(self):
        pointer = C.POINTER(Sublayer)()
        key = GUID.from_text(SUBLAYER_KEY)
        status = self.dll.FwpmSubLayerGetByKey0(self.handle, C.byref(key), C.byref(pointer))
        if status == NOT_FOUND_SUBLAYER:
            return None
        checked('FwpmSubLayerGetByKey0', status)
        try:
            return validate_sublayer(describe_sublayer(pointer.contents))
        finally:
            self.free(pointer)

    def inspect(self):
        app_id = self.app_id()
        if self.get_sublayer() is None:
            raise RuntimeError('Project WFP sublayer absent')
        snapshots = {}
        for family in LAYERS:
            snapshot = self.get_filter(family)
            if snapshot is None:
                raise RuntimeError('Project WFP filter absent: ' + family)
            snapshots[family] = validate_filter(snapshot, family, app_id)
        return {'program': str(PROGRAM), 'sublayer': self.get_sublayer(), 'filters': snapshots}

    def change(self, action):
        if action not in {'install', 'remove'} or not C.windll.shell32.IsUserAnAdmin():
            raise RuntimeError('An administrator terminal is required for explicit install/remove only')
        app_id = self.app_id()
        checked('FwpmTransactionBegin0', self.dll.FwpmTransactionBegin0(self.handle, 0))
        try:
            sublayer = self.get_sublayer()
            if action == 'install' and sublayer is None:
                item = make_sublayer()
                checked('FwpmSubLayerAdd0', self.dll.FwpmSubLayerAdd0(self.handle, C.byref(item), None))
            for family in LAYERS:
                existing = self.get_filter(family)
                if existing is not None:
                    validate_filter(existing, family, app_id)
                if action == 'install' and existing is None:
                    item = make_filter(family, app_id)
                    identifier = C.c_uint64()
                    checked('FwpmFilterAdd0', self.dll.FwpmFilterAdd0(self.handle, C.byref(item), None, C.byref(identifier)))
                if action == 'remove' and existing is not None:
                    key = GUID.from_text(FILTER_KEYS[family])
                    checked('FwpmFilterDeleteByKey0', self.dll.FwpmFilterDeleteByKey0(self.handle, C.byref(key)))
            if action == 'remove' and sublayer is not None:
                key = GUID.from_text(SUBLAYER_KEY)
                checked('FwpmSubLayerDeleteByKey0', self.dll.FwpmSubLayerDeleteByKey0(self.handle, C.byref(key)))
            checked('FwpmTransactionCommit0', self.dll.FwpmTransactionCommit0(self.handle))
        except BaseException:
            self.dll.FwpmTransactionAbort0(self.handle)
            raise
        return self.inspect() if action == 'install' else {'removed_filter_keys': FILTER_KEYS, 'removed_sublayer': SUBLAYER_KEY}
