"""Differential semantic verification for Game Boy Advance (ARMv4T) functions via Unicorn.

Compares the original ROM function bytes against a candidate compiled by the project's
compiler (`agbcc`) inside deterministic demand-paged Unicorn Engine sandboxes. No
external toolchain beyond the project's own compiler and `unicorn` is required: the
actual cartridge ROM is mapped read-only at `0x08000000` so literal pools, `.rodata`
tables, switch jump tables, and globals resolve at their real addresses, while external
calls and BIOS SWIs are intercepted deterministically.
"""

from __future__ import annotations

import math
import re
import struct
import time
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import capstone
from elftools.elf.elffile import ELFFile
from elftools.elf.relocation import RelocationSection

from ...arch.arm import (
    R_ARM_ABS32,
    R_ARM_CALL,
    R_ARM_JUMP24,
    R_ARM_PC24,
    R_ARM_THM_CALL,
    R_ARM_V4BX,
    arm_b_dest,
    thumb_bl_dest,
)
from ...elfobj import _function_symbols
from ...network import NetworkError

ROM_BASE = 0x08000000
ROM_END = 0x0A000000

IWRAM_BASE = 0x03000000
IWRAM_SIZE = 0x00008000
IWRAM_GLOBALS_SIZE = 0x00007000  # 0x03000000..0x03007000 (verified across runs)
STACK_PAGE = 0x03007000          # 0x03007000..0x03008000 (excluded from dirty diff)
STACK_INIT_SP = 0x03007F00

CAND_CODE_BASE = 0x0C000000
CAND_CODE_SIZE = 0x00010000
CAND_DATA_BASE = 0x0C020000
CAND_DATA_SIZE = 0x00010000
CAND_STUB_THUMB = 0x0C100000  # +1 MiB from CAND_CODE_BASE: within Thumb +-4 MiB bl reach
CAND_STUB_ARM = 0x0C110000
STUB_SIZE = 0x00010000
SENTINEL_PC = 0x0C200000

HEAP_MIN = 0x02000000   # GBA EWRAM base
HEAP_MASK = 0x0003FFFC  # 4-byte aligned pointers inside 256 KB EWRAM
NULL_GUARD_MAX = 0x00010000
MAX_DEMAND_PGS = 64
MAX_INSNS = 50_000
EXCP_SWI = 2

THUMB_STUB_SLOT = b"\x70\x47\xc0\x46"  # bx lr; mov r8, r8 (ARMv4T Thumb-1 nop)
ARM_STUB_SLOT = b"\x1e\xff\x2f\xe1"    # bx lr (ARM)

_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_LINE_COMMENT = re.compile(r"//[^\n]*")


def _require_unicorn():
    try:
        import unicorn
        from unicorn import arm_const
    except ImportError as exc:
        raise NetworkError(
            "verify_semantics requires the `unicorn` Python package (install dependencies with `uv sync`)."
        ) from exc
    return unicorn, arm_const


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def _synth_page(seed: int, page_addr: int) -> bytes:
    """Stateless deterministic 4 KB page with ~15% pointer bias into GBA EWRAM."""
    words = []
    st = _splitmix64(seed ^ page_addr)
    for _ in range(1024):
        st = _splitmix64(st)
        w = st & 0xFFFFFFFF
        if (st >> 56) < 38:
            w = HEAP_MIN | (w & HEAP_MASK)
        words.append(w)
    return struct.pack("<1024I", *words)


def _s32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x & 0x80000000 else x


def _trunc_div_rem(num: int, denom: int) -> tuple[int, int]:
    q = int(abs(num) // abs(denom))
    if (num < 0) ^ (denom < 0):
        q = -q
    return q & 0xFFFFFFFF, (num - q * denom) & 0xFFFFFFFF


def _encode_thumb_bl(pc: int, target: int) -> bytes:
    off = (target & ~1) - (pc + 4)
    if not (-0x400000 <= off <= 0x3FFFFE):
        raise NetworkError(f"Thumb bl target 0x{target:08X} out of range from 0x{pc:08X}")
    h1 = 0xF000 | ((off >> 12) & 0x7FF)
    h2 = 0xF800 | ((off >> 1) & 0x7FF)
    return struct.pack("<HH", h1, h2)


def _encode_arm_b(existing_word: int, pc: int, target: int) -> bytes:
    off = (target & ~3) - (pc + 8)
    if not (-0x2000000 <= off <= 0x1FFFFFC):
        raise NetworkError(f"ARM branch target 0x{target:08X} out of range from 0x{pc:08X}")
    imm = (off >> 2) & 0x00FFFFFF
    return struct.pack("<I", (existing_word & 0xFF000000) | imm)


def _defined(sym) -> bool:
    return isinstance(sym["st_shndx"], int) and sym["st_shndx"] != 0


def _sym_name(elf: ELFFile, symtab, idx: int):
    sym = symtab.get_symbol(idx)
    if sym["st_info"]["type"] == "STT_SECTION":
        return elf.get_section(sym["st_shndx"]).name, sym, True
    return sym.name, sym, False


def _split_params(param_text: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in param_text:
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def infer_signature(source: str, name: str, ref_code: bytes, ref_thumb: bool) -> tuple[list[str], bool]:
    """Infer up to 4 argument types ('ptr' | 'int') and whether the return type is `void`."""
    cleaned = _LINE_COMMENT.sub("", _BLOCK_COMMENT.sub(" ", source or ""))
    arg_types: list[str] = []
    is_void = False

    # Locate the function definition header (`... name(params) {`).
    pattern = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pattern.finditer(cleaned):
        idx = m.end()
        depth = 1
        while idx < len(cleaned) and depth > 0:
            if cleaned[idx] == "(":
                depth += 1
            elif cleaned[idx] == ")":
                depth -= 1
            idx += 1
        if depth != 0:
            continue
        after = cleaned[idx:].lstrip()
        if not after.startswith("{"):
            continue
        prefix = cleaned[max(0, m.start() - 120):m.start()]
        prefix_line = re.split(r"[;{}]", prefix)[-1].strip()
        is_void = bool(re.search(r"\bvoid\s*$", prefix_line))
        params_raw = cleaned[m.end():idx - 1].strip()
        if params_raw and params_raw != "void":
            for p in _split_params(params_raw)[:4]:
                arg_types.append("ptr" if ("*" in p or "[" in p) else "int")
        break

    # Supplement from the original machine code: if r0..r3 is dereferenced before being written,
    # treat it as a pointer even when the C draft still uses `s32 arg0`.
    mode = capstone.CS_MODE_THUMB if ref_thumb else capstone.CS_MODE_ARM
    md = capstone.Cs(capstone.CS_ARCH_ARM, mode)
    md.detail = True
    written: set[str] = set()
    deref_args: set[int] = set()
    for insn in list(md.disasm(ref_code, 0))[:24]:
        for op in insn.operands:
            if op.type == capstone.arm.ARM_OP_MEM and op.mem.base != 0:
                bname = insn.reg_name(op.mem.base)
                if bname in ("r0", "r1", "r2", "r3") and bname not in written:
                    deref_args.add(int(bname[1]))
        _reads, writes = insn.regs_access()
        for r in writes:
            rname = insn.reg_name(r)
            if rname in ("r0", "r1", "r2", "r3"):
                written.add(rname)
        if insn.group(capstone.CS_GRP_JUMP) or insn.group(capstone.CS_GRP_RET) or insn.mnemonic == "bl":
            break

    needed_len = max(len(arg_types), (max(deref_args) + 1) if deref_args else 0)
    while len(arg_types) < needed_len:
        arg_types.append("int")
    for idx in deref_args:
        if idx < 4:
            arg_types[idx] = "ptr"
    return arg_types, is_void


@dataclass
class RelocatedCandidate:
    code: bytes
    thumb: bool
    data: bytes
    stubs: dict[int, tuple[int, bool]]  # slot -> (callee_even_addr, is_thumb)
    ext_callees: dict[int, bool]        # callee_even_addr -> is_thumb


def relocate_candidate_elf(
    obj: bytes,
    name: str,
    target_vram: int,
    target_thumb: bool,
    symbols,
) -> RelocatedCandidate:
    """Extract and relocate `name` (plus any local data sections) from a compiled ARM/Thumb ELF object."""
    elf = ELFFile(BytesIO(obj))
    found = _function_symbols(elf).get(name)
    if found is None:
        raise NetworkError(f"the compiled object has no function named `{name}`")
    shndx, raw_start, size = found
    cand_thumb = bool(raw_start & 1) if raw_start else target_thumb
    start = raw_start & ~1
    section = elf.get_section(shndx)
    raw_sec_data = section.data()
    if size <= 0 or start + size > len(raw_sec_data):
        raise NetworkError(f"`{name}` has empty or out-of-range code in compiled object")
    code = bytearray(raw_sec_data[start:start + size])

    # Collect relocation sections keyed by target section index.
    relocs_by_sec: dict[int, list[tuple[int, int, str, Any, bool]]] = {}
    for rsec in elf.iter_sections():
        if not isinstance(rsec, RelocationSection):
            continue
        symtab = elf.get_section(rsec["sh_link"])
        entries = []
        for rel in rsec.iter_relocations():
            sname, sym, is_sec = _sym_name(elf, symtab, rel["r_info_sym"])
            entries.append((rel["r_offset"], rel["r_info_type"], sname, sym, is_sec))
        relocs_by_sec.setdefault(rsec["sh_info"], []).extend(entries)

    # Copy any local data/rodata/bss sections referenced by `name` (transitively).
    local_sec_off: dict[int, int] = {}
    cand_data = bytearray()

    def ensure_local_section(sec_idx: int) -> int:
        if sec_idx in local_sec_off:
            return local_sec_off[sec_idx]
        sec = elf.get_section(sec_idx)
        while len(cand_data) % 4:
            cand_data.append(0)
        off = len(cand_data)
        if off + sec["sh_size"] > CAND_DATA_SIZE:
            raise NetworkError(f"`{name}` local data exceeds {CAND_DATA_SIZE} bytes")
        if sec["sh_type"] == "SHT_NOBITS":
            cand_data.extend(bytes(sec["sh_size"]))
        else:
            cand_data.extend(sec.data())
        local_sec_off[sec_idx] = off
        return off

    callee_to_slot: dict[int, int] = {}
    stubs: dict[int, tuple[int, bool]] = {}
    ext_callees: dict[int, bool] = {}

    def get_stub_slot(callee_addr: int, is_thumb_call: bool) -> int:
        even = callee_addr & ~1
        if even not in callee_to_slot:
            slot = len(callee_to_slot)
            if slot * 4 >= STUB_SIZE:
                raise NetworkError(f"`{name}` references too many external calls for verification stubs")
            callee_to_slot[even] = slot
            stubs[slot] = (even, is_thumb_call)
            ext_callees.setdefault(even, is_thumb_call)
        return callee_to_slot[even]

    def resolve_external(sname: str) -> int:
        base = symbols.resolve(sname)
        if base is None:
            raise NetworkError(
                f"verify_semantics cannot resolve `{sname}` (use the name the assembly shows or rename_symbol first)"
            )
        return base

    def apply_reloc(buf: bytearray, buf_base: int, at: int, rtype: int, sname: str, sym, is_sec: bool) -> None:
        if rtype == R_ARM_V4BX:
            return
        pc = buf_base + at
        if rtype == R_ARM_THM_CALL:
            if at + 4 > len(buf):
                return
            if sname == name or (_defined(sym) and sym["st_shndx"] == shndx and (sym["st_value"] & ~1) == start):
                buf[at:at + 4] = _encode_thumb_bl(pc, CAND_CODE_BASE)
                return
            dest = resolve_external(sname)
            slot = get_stub_slot(dest, True)
            buf[at:at + 4] = _encode_thumb_bl(pc, CAND_STUB_THUMB + 4 * slot)
        elif rtype in (R_ARM_PC24, R_ARM_CALL, R_ARM_JUMP24):
            if at + 4 > len(buf):
                return
            existing = int.from_bytes(buf[at:at + 4], "little")
            if sname == name or (_defined(sym) and sym["st_shndx"] == shndx and (sym["st_value"] & ~1) == start):
                buf[at:at + 4] = _encode_arm_b(existing, pc, CAND_CODE_BASE)
                return
            dest = resolve_external(sname)
            slot = get_stub_slot(dest, False)
            buf[at:at + 4] = _encode_arm_b(existing, pc, CAND_STUB_ARM + 4 * slot)
        elif rtype == R_ARM_ABS32:
            if at + 4 > len(buf):
                return
            addend = int.from_bytes(buf[at:at + 4], "little")
            if _defined(sym) and sym["st_shndx"] == shndx:
                sym_off = 0 if is_sec else (sym["st_value"] & ~1)
                low_bit = 1 if (not is_sec and (sym["st_value"] & 1)) else 0
                val = CAND_CODE_BASE + ((sym_off + addend - start) & 0xFFFFFFFF)
                val |= low_bit
            elif not _defined(sym) or (not is_sec and symbols.resolve(sname) is not None):
                base = resolve_external(sname)
                val = (base + addend) & 0xFFFFFFFF
                if ROM_BASE <= (val & ~1) < ROM_END and sname in symbols.by_name and symbols.by_name[sname].kind == "func":
                    ext_callees.setdefault(val & ~1, bool(val & 1) if (val & 1) else True)
            else:
                sec_off = ensure_local_section(sym["st_shndx"])
                sym_off = 0 if is_sec else sym["st_value"]
                val = CAND_DATA_BASE + sec_off + sym_off + addend
            buf[at:at + 4] = struct.pack("<I", val & 0xFFFFFFFF)
        else:
            raise NetworkError(f"verify_semantics does not support ARM relocation type {rtype}")

    # Patch relocations inside the candidate function code.
    for r_off, rtype, sname, sym, is_sec in relocs_by_sec.get(shndx, ()):
        at = r_off - start
        if 0 <= at < len(code):
            apply_reloc(code, CAND_CODE_BASE, at, rtype, sname, sym, is_sec)

    # Patch relocations inside any copied local data sections (iterating until transitive closure settles).
    patched_secs: set[int] = set()
    while len(patched_secs) < len(local_sec_off):
        pending = [sec_idx for sec_idx in local_sec_off if sec_idx not in patched_secs]
        for sec_idx in pending:
            patched_secs.add(sec_idx)
            sec_base = local_sec_off[sec_idx]
            sec_size = elf.get_section(sec_idx)["sh_size"]
            for r_off, rtype, sname, sym, is_sec in relocs_by_sec.get(sec_idx, ()):
                if 0 <= r_off <= sec_size - 4:
                    # Temporarily slice & patch at `sec_base + r_off` directly inside `cand_data`.
                    apply_reloc(cand_data, CAND_DATA_BASE, sec_base + r_off, rtype, sname, sym, is_sec)

    return RelocatedCandidate(
        code=bytes(code),
        thumb=cand_thumb,
        data=bytes(cand_data),
        stubs=stubs,
        ext_callees=ext_callees,
    )


def _scan_static_callees(ref_code: bytes, ref_vram: int, ref_thumb: bool, relocs: list[tuple[int, int, int]]) -> dict[int, bool]:
    out: dict[int, bool] = {}
    ref_end = ref_vram + len(ref_code)
    self_even = ref_vram & ~1
    if ref_thumb:
        for at in range(0, len(ref_code) - 3, 2):
            dest = thumb_bl_dest(ref_code, at, ref_vram + at)
            if dest is not None:
                even = dest & ~1
                if even != self_even and not (ref_vram <= even < ref_end):
                    out.setdefault(even, True)
    else:
        for at in range(0, len(ref_code) - 3, 4):
            dest = arm_b_dest(ref_code, at, ref_vram + at)
            if dest is not None:
                even = dest & ~1
                if even != self_even and not (ref_vram <= even < ref_end):
                    out.setdefault(even, False)
    for _off, kind, addr in relocs:
        if kind == R_ARM_THM_CALL:
            even = addr & ~1
            if even != self_even and not (ref_vram <= even < ref_end):
                out.setdefault(even, True)
        elif kind in (R_ARM_PC24, R_ARM_CALL, R_ARM_JUMP24):
            even = addr & ~1
            if even != self_even and not (ref_vram <= even < ref_end):
                out.setdefault(even, False)
    return out


@dataclass
class _Trace:
    status: str
    ret_r0: int
    final_sp: int
    callee_saved: tuple[int, ...]
    events: list[tuple]
    dirty_pages: dict[int, bytes]
    discovered_stub: tuple[int, bool] | None = None


class _GbaSandbox:
    """Reusable Unicorn Engine sandbox for fast deterministic GBA function execution."""

    def __init__(
        self,
        *,
        rom: bytes,
        ref_vram: int,
        ref_code: bytes,
        cand_code: bytes | None = None,
        cand_data: bytes | None = None,
        cand_stubs: dict[int, tuple[int, bool]] | None = None,
    ) -> None:
        unicorn, ac = _require_unicorn()
        self._uc_mod = unicorn
        self._ac = ac
        self.uc = unicorn.Uc(unicorn.UC_ARCH_ARM, unicorn.UC_MODE_ARM | unicorn.UC_MODE_LITTLE_ENDIAN)
        self.ref_vram = ref_vram
        self.ref_end = ref_vram + len(ref_code)
        self.is_cand = cand_code is not None
        self.cand_data_init = cand_data or b""
        self.cand_stubs = cand_stubs or {}
        self.rom_stub_addrs: set[int] = set()

        # Map ROM (padded to cover at least ref_code and 4 KB aligned).
        rom_need = len(rom)
        if ROM_BASE <= ref_vram < ROM_END:
            rom_need = max(rom_need, (ref_vram - ROM_BASE) + len(ref_code))
        self.rom_map_size = max(0x1000, (rom_need + 0xFFF) & ~0xFFF)
        self.uc.mem_map(ROM_BASE, self.rom_map_size, unicorn.UC_PROT_READ | unicorn.UC_PROT_EXEC)
        if rom:
            self.uc.mem_write(ROM_BASE, rom)
        if ROM_BASE <= ref_vram < ROM_END:
            self.uc.mem_write(ref_vram, ref_code)
        elif not self.is_cand:
            page = ref_vram & ~0xFFF
            sz = max(0x1000, ((ref_vram + len(ref_code) - page) + 0xFFF) & ~0xFFF)
            self.uc.mem_map(page, sz, unicorn.UC_PROT_READ | unicorn.UC_PROT_EXEC)
            self.uc.mem_write(ref_vram, ref_code)

        # Map IWRAM (globals + stack) and Sentinel return page.
        self.uc.mem_map(IWRAM_BASE, IWRAM_SIZE, unicorn.UC_PROT_READ | unicorn.UC_PROT_WRITE)
        self.uc.mem_map(SENTINEL_PC, 0x1000, unicorn.UC_PROT_READ | unicorn.UC_PROT_EXEC)
        self.uc.mem_write(SENTINEL_PC, THUMB_STUB_SLOT)

        if self.is_cand:
            assert cand_code is not None
            self.cand_code_map_size = max(CAND_CODE_SIZE, ((len(cand_code) + 0xFFF) & ~0xFFF))
            self.uc.mem_map(CAND_CODE_BASE, self.cand_code_map_size, unicorn.UC_PROT_READ | unicorn.UC_PROT_EXEC)
            self.uc.mem_write(CAND_CODE_BASE, cand_code)
            self.uc.mem_map(CAND_DATA_BASE, CAND_DATA_SIZE, unicorn.UC_PROT_READ | unicorn.UC_PROT_WRITE)
            self.uc.mem_map(CAND_STUB_THUMB, STUB_SIZE, unicorn.UC_PROT_READ | unicorn.UC_PROT_EXEC)
            self.uc.mem_write(CAND_STUB_THUMB, THUMB_STUB_SLOT * (STUB_SIZE // 4))
            self.uc.mem_map(CAND_STUB_ARM, STUB_SIZE, unicorn.UC_PROT_READ | unicorn.UC_PROT_EXEC)
            self.uc.mem_write(CAND_STUB_ARM, ARM_STUB_SLOT * (STUB_SIZE // 4))

        # Per-run mutable state referenced by hooks.
        self._seed = 0
        self._seq = 0
        self._events: list[tuple] = []
        self._mapped_demand: set[int] = set()
        self._discovered: tuple[int, bool] | None = None
        self._swi_fault = False

        self._arg_regs = (ac.UC_ARM_REG_R0, ac.UC_ARM_REG_R1, ac.UC_ARM_REG_R2, ac.UC_ARM_REG_R3)
        self._callee_saved = (
            ac.UC_ARM_REG_R4,
            ac.UC_ARM_REG_R5,
            ac.UC_ARM_REG_R6,
            ac.UC_ARM_REG_R7,
            ac.UC_ARM_REG_R8,
            ac.UC_ARM_REG_R9,
            ac.UC_ARM_REG_R10,
            ac.UC_ARM_REG_R11,
        )

        self._install_hooks()

    def patch_rom_stub(self, addr_even: int, is_thumb: bool) -> None:
        addr_even &= ~1
        if not (ROM_BASE <= addr_even <= ROM_BASE + self.rom_map_size - 4):
            return
        if self.ref_vram <= addr_even < self.ref_end:
            return
        if addr_even in self.rom_stub_addrs:
            return
        self.uc.mem_write(addr_even, THUMB_STUB_SLOT if is_thumb else ARM_STUB_SLOT)
        self.rom_stub_addrs.add(addr_even)

    def _poison_volatiles(self, mu, mix: int) -> None:
        ac = self._ac
        mu.reg_write(ac.UC_ARM_REG_R12, (mix ^ 0xA5A5A5A5) & 0xFFFFFFFF)
        cpsr = mu.reg_read(ac.UC_ARM_REG_CPSR)
        mu.reg_write(ac.UC_ARM_REG_CPSR, (cpsr & 0x0FFFFFFF) | ((mix & 0xF) << 28))

    def _map_demand_page(self, mu, addr: int) -> bool:
        if addr < NULL_GUARD_MAX or len(self._mapped_demand) >= MAX_DEMAND_PGS:
            return False
        pg = addr & ~0xFFF
        if IWRAM_BASE <= pg < IWRAM_BASE + IWRAM_SIZE:
            return True
        if ROM_BASE <= pg < ROM_BASE + self.rom_map_size:
            return False
        if SENTINEL_PC <= pg < SENTINEL_PC + 0x1000:
            return False
        if self.is_cand and (
            CAND_CODE_BASE <= pg < CAND_CODE_BASE + self.cand_code_map_size
            or CAND_DATA_BASE <= pg < CAND_DATA_BASE + CAND_DATA_SIZE
            or CAND_STUB_THUMB <= pg < CAND_STUB_ARM + STUB_SIZE
        ):
            return False
        if pg in self._mapped_demand:
            return True
        mu.mem_map(pg, 0x1000, self._uc_mod.UC_PROT_READ | self._uc_mod.UC_PROT_WRITE)
        mu.mem_write(pg, _synth_page(self._seed, pg))
        self._mapped_demand.add(pg)
        return True

    def _ensure_range(self, mu, start: int, length: int) -> bool:
        if length <= 0:
            return True
        end = (start + length - 1) & ~0xFFF
        for pg in range(start & ~0xFFF, end + 1, 0x1000):
            if not self._map_demand_page(mu, pg):
                return False
        return True

    def _handle_stub(self, mu, callee_even: int) -> None:
        args = tuple(mu.reg_read(r) for r in self._arg_regs)
        self._events.append(("CALL", callee_even, args))
        self._seq += 1
        mix = _splitmix64(self._seed ^ (callee_even << 12) ^ self._seq ^ args[0] ^ (args[1] << 32)) & 0xFFFFFFFF
        ac = self._ac
        mu.reg_write(ac.UC_ARM_REG_R0, mix)
        mu.reg_write(ac.UC_ARM_REG_R1, (mix ^ 0x55555555) & 0xFFFFFFFF)
        mu.reg_write(ac.UC_ARM_REG_R2, (mix ^ 0x33333333) & 0xFFFFFFFF)
        mu.reg_write(ac.UC_ARM_REG_R3, (mix ^ 0x0F0F0F0F) & 0xFFFFFFFF)
        self._poison_volatiles(mu, mix)

    def _install_hooks(self) -> None:
        u = self._uc_mod
        ac = self._ac

        def hook_unmapped(mu, _access, address, _size, _value, _ud) -> bool:
            return self._map_demand_page(mu, address)

        def hook_rom_outside(mu, addr, _size, _ud) -> None:
            even = addr & ~1
            if even in self.rom_stub_addrs:
                self._handle_stub(mu, even)
                return
            is_thumb = bool(mu.reg_read(ac.UC_ARM_REG_CPSR) & 0x20)
            self._discovered = (even, is_thumb)
            mu.emu_stop()

        def hook_cand_stub(mu, addr, _size, _ud) -> None:
            if addr < CAND_STUB_ARM:
                slot = (addr - CAND_STUB_THUMB) // 4
            else:
                slot = (addr - CAND_STUB_ARM) // 4
            entry = self.cand_stubs.get(slot)
            if entry is not None:
                self._handle_stub(mu, entry[0])

        def hook_swi(mu, intno, _ud) -> None:
            if intno != EXCP_SWI:
                self._swi_fault = True
                mu.emu_stop()
                return
            pc = mu.reg_read(ac.UC_ARM_REG_PC)
            is_thumb = bool(mu.reg_read(ac.UC_ARM_REG_CPSR) & 0x20)
            swi_id, op_hi = mu.mem_read(pc - 2, 2)
            if op_hi != (0xDF if is_thumb else 0xEF):
                self._events.append(("SWI_BAD_OP", swi_id, op_hi))
                self._swi_fault = True
                mu.emu_stop()
                return
            r0, r1, r2, r3 = (mu.reg_read(r) for r in self._arg_regs)
            if swi_id in (0x06, 0x07):  # BIOS Div / DivArm
                num, den = (_s32(r0), _s32(r1)) if swi_id == 0x06 else (_s32(r1), _s32(r0))
                if den == 0:
                    self._events.append(("SWI_DIV0", swi_id))
                    self._swi_fault = True
                    mu.emu_stop()
                    return
                q, rem = _trunc_div_rem(num, den)
                mu.reg_write(ac.UC_ARM_REG_R0, q)
                mu.reg_write(ac.UC_ARM_REG_R1, rem)
                mu.reg_write(ac.UC_ARM_REG_R3, abs(_s32(q)) & 0xFFFFFFFF)
                self._poison_volatiles(mu, q ^ rem)
            elif swi_id == 0x08:  # BIOS Sqrt
                mu.reg_write(ac.UC_ARM_REG_R0, math.isqrt(r0) & 0xFFFF)
                self._poison_volatiles(mu, r0)
            elif swi_id in (0x0B, 0x0C):  # BIOS CpuSet / CpuFastSet
                cnt = r2 & 0x1FFFFF
                width = 4 if (swi_id == 0x0C or (r2 & (1 << 26))) else 2
                fixed_src = bool(r2 & (1 << 24))
                nbytes = cnt * width
                if nbytes > 0x20000 or not (
                    self._ensure_range(mu, r0, width if fixed_src else nbytes)
                    and self._ensure_range(mu, r1, nbytes)
                ):
                    self._events.append(("SWI_FAULT", swi_id))
                    self._swi_fault = True
                    mu.emu_stop()
                    return
                if nbytes > 0:
                    data = bytes(mu.mem_read(r0, width)) * cnt if fixed_src else bytes(mu.mem_read(r0, nbytes))
                    mu.mem_write(r1, data)
                self._poison_volatiles(mu, r2)
            else:
                self._events.append(("SWI", swi_id, (r0, r1, r2, r3)))
                self._seq += 1
                mix = _splitmix64(self._seed ^ (swi_id << 24) ^ self._seq ^ r0) & 0xFFFFFFFF
                mu.reg_write(ac.UC_ARM_REG_R0, mix)
                self._poison_volatiles(mu, mix)

        self.uc.hook_add(u.UC_HOOK_MEM_READ_UNMAPPED | u.UC_HOOK_MEM_WRITE_UNMAPPED, hook_unmapped)
        self.uc.hook_add(u.UC_HOOK_INTR, hook_swi)
        rom_end_mapped = ROM_BASE + self.rom_map_size - 1
        if ROM_BASE <= self.ref_vram < rom_end_mapped:
            if self.ref_vram > ROM_BASE:
                self.uc.hook_add(u.UC_HOOK_CODE, hook_rom_outside, begin=ROM_BASE, end=self.ref_vram - 1)
            if self.ref_end <= rom_end_mapped:
                self.uc.hook_add(u.UC_HOOK_CODE, hook_rom_outside, begin=self.ref_end, end=rom_end_mapped)
        else:
            self.uc.hook_add(u.UC_HOOK_CODE, hook_rom_outside, begin=ROM_BASE, end=rom_end_mapped)
        if self.is_cand:
            self.uc.hook_add(
                u.UC_HOOK_CODE,
                hook_cand_stub,
                begin=CAND_STUB_THUMB,
                end=CAND_STUB_ARM + STUB_SIZE - 4,
            )

    def run(self, entry_addr: int, entry_thumb: bool, seed: int, init_args: list[int]) -> _Trace:
        ac = self._ac
        self._seed = seed
        self._seq = 0
        self._events = []
        self._discovered = None
        self._swi_fault = False

        # Reset IWRAM deterministically per seed.
        iwram_baseline: dict[int, bytes] = {}
        for off in range(0, IWRAM_SIZE, 0x1000):
            pg = IWRAM_BASE + off
            data = _synth_page(seed, pg)
            self.uc.mem_write(pg, data)
            if off < IWRAM_GLOBALS_SIZE:
                iwram_baseline[pg] = data

        if self.is_cand and self.cand_data_init:
            self.uc.mem_write(CAND_DATA_BASE, self.cand_data_init)

        # Initialize AAPCS registers cleanly.
        self.uc.reg_write(ac.UC_ARM_REG_CPSR, 0x10 | (0x20 if entry_thumb else 0))
        self.uc.reg_write(ac.UC_ARM_REG_SP, STACK_INIT_SP)
        self.uc.reg_write(ac.UC_ARM_REG_LR, SENTINEL_PC | (1 if entry_thumb else 0))
        for i, reg in enumerate(self._arg_regs):
            self.uc.reg_write(reg, (init_args[i] if i < len(init_args) else 0) & 0xFFFFFFFF)
        self.uc.reg_write(ac.UC_ARM_REG_R12, 0xA5A55A5A)
        for i, reg in enumerate(self._callee_saved):
            self.uc.reg_write(reg, 0xC0DE0000 | i)

        status = "OK"
        try:
            self.uc.emu_start(entry_addr | (1 if entry_thumb else 0), SENTINEL_PC, count=MAX_INSNS)
        except self._uc_mod.UcError as exc:
            status = f"FAULT:{exc.errno}"
        else:
            if self._discovered is not None:
                status = "DISCOVERED_STUB"
            elif self._swi_fault:
                status = "SWI_FAULT"
            elif self.uc.reg_read(ac.UC_ARM_REG_PC) != SENTINEL_PC:
                status = "TIMEOUT"

        dirty: dict[int, bytes] = {}
        if self._discovered is None:
            for pg, orig in iwram_baseline.items():
                cur = bytes(self.uc.mem_read(pg, 0x1000))
                if cur != orig:
                    dirty[pg] = cur
            for pg in self._mapped_demand:
                cur = bytes(self.uc.mem_read(pg, 0x1000))
                if cur != _synth_page(seed, pg):
                    dirty[pg] = cur

        for pg in self._mapped_demand:
            self.uc.mem_unmap(pg, 0x1000)
        self._mapped_demand.clear()

        return _Trace(
            status=status,
            ret_r0=self.uc.reg_read(ac.UC_ARM_REG_R0),
            final_sp=self.uc.reg_read(ac.UC_ARM_REG_SP),
            callee_saved=tuple(self.uc.reg_read(r) for r in self._callee_saved),
            events=list(self._events),
            dirty_pages=dirty,
            discovered_stub=self._discovered,
        )

    def close(self) -> None:
        try:
            self.uc.close()
        except Exception:
            pass


def _gen_fuzz_args(arg_types: list[str], seed: int) -> list[int]:
    edge_ints = (0, 1, 0xFFFFFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFF, 0xFF, 0xFFFFFFFE, 0x100, 0x8000)
    args: list[int] = []
    st = _splitmix64(seed ^ 0xA11CE5EED)
    for idx in range(4):
        ty = arg_types[idx] if idx < len(arg_types) else "int"
        st = _splitmix64(st ^ idx)
        if ty == "ptr":
            if seed > 8 and (st & 0x1F) == 0:
                args.append(0)
            else:
                args.append(HEAP_MIN | (st & HEAP_MASK))
        else:
            args.append(edge_ints[(seed + idx) % len(edge_ints)] if seed < 24 else (st & 0xFFFFFFFF))
    return args


def _first_page_diff(a: bytes, b: bytes) -> tuple[int, int, int]:
    for off in range(0, len(a), 4):
        if a[off:off + 4] != b[off:off + 4]:
            va = struct.unpack_from("<I", a, off)[0]
            vb = struct.unpack_from("<I", b, off)[0]
            return off, va, vb
    return 0, 0, 0


def _compare_traces(
    seed: int,
    args: list[int],
    t_ref: _Trace,
    t_cand: _Trace,
    is_void: bool,
    argc: int,
) -> str | None:
    shown_args = ", ".join(f"r{i}=0x{args[i]:08x}" for i in range(max(1, argc)))
    if t_ref.status != t_cand.status:
        return (
            f"SEMANTIC DIVERGENCE on trial {seed} ({shown_args}):\n"
            f"  exit status ref={t_ref.status} vs cand={t_cand.status}\n"
            "Fix this logic/memory fault difference before chasing register allocation or instruction order."
        )
    if t_ref.events != t_cand.events:
        return (
            f"SEMANTIC DIVERGENCE on trial {seed} ({shown_args}):\n"
            f"  call/SWI trace ref={t_ref.events[:2]} vs cand={t_cand.events[:2]}\n"
            "Fix this call order/argument difference before chasing register allocation or instruction order."
        )
    if t_ref.status == "OK":
        if not is_void and t_ref.ret_r0 != t_cand.ret_r0:
            return (
                f"SEMANTIC DIVERGENCE on trial {seed} ({shown_args}):\n"
                f"  return r0 ref=0x{t_ref.ret_r0:08x} vs cand=0x{t_cand.ret_r0:08x}\n"
                "Fix this return value difference before chasing register allocation or instruction order."
            )
        if t_ref.final_sp != STACK_INIT_SP or t_cand.final_sp != STACK_INIT_SP:
            return (
                f"SEMANTIC DIVERGENCE on trial {seed} ({shown_args}):\n"
                f"  stack imbalance ref_sp=0x{t_ref.final_sp:08x} vs cand_sp=0x{t_cand.final_sp:08x}\n"
                "Fix this calling-convention/stack difference before chasing register allocation."
            )
        if t_ref.callee_saved != t_cand.callee_saved:
            return (
                f"SEMANTIC DIVERGENCE on trial {seed} ({shown_args}):\n"
                "  callee-saved register mismatch (r4..r11)\n"
                "Fix this ABI difference before chasing register allocation."
            )
    if t_ref.dirty_pages != t_cand.dirty_pages:
        all_pgs = sorted(set(t_ref.dirty_pages) | set(t_cand.dirty_pages))
        diff_pg = next(p for p in all_pgs if t_ref.dirty_pages.get(p) != t_cand.dirty_pages.get(p))
        base = _synth_page(seed, diff_pg)
        off, va, vb = _first_page_diff(t_ref.dirty_pages.get(diff_pg, base), t_cand.dirty_pages.get(diff_pg, base))
        return (
            f"SEMANTIC DIVERGENCE on trial {seed} ({shown_args}):\n"
            f"  memory mismatch at 0x{diff_pg + off:08x} (ref=0x{va:08x} vs cand=0x{vb:08x})\n"
            "Fix this memory write difference before chasing register allocation or instruction order."
        )
    return None


def verify_gba_binaries(
    *,
    ref_code: bytes,
    ref_vram: int,
    ref_thumb: bool,
    cand_code: bytes,
    cand_thumb: bool,
    rom: bytes = b"",
    cand_data: bytes = b"",
    cand_stubs: dict[int, tuple[int, bool]] | None = None,
    ext_callees: dict[int, bool] | None = None,
    relocs: list[tuple[int, int, int]] | None = None,
    arg_types: list[str] | None = None,
    is_void: bool = False,
    num_trials: int = 256,
    timeout_s: float = 3.0,
) -> str:
    """Differentially fuzz `ref_code` against `cand_code` inside Unicorn GBA sandboxes."""
    _require_unicorn()
    t0 = time.monotonic()
    inferred_args, inferred_void = infer_signature("", "", ref_code, ref_thumb)
    eff_args = list(arg_types) if arg_types is not None else inferred_args
    eff_void = is_void if arg_types is not None else inferred_void

    sb_ref = _GbaSandbox(rom=rom, ref_vram=ref_vram, ref_code=ref_code)
    sb_cand = _GbaSandbox(
        rom=rom,
        ref_vram=ref_vram,
        ref_code=ref_code,
        cand_code=cand_code,
        cand_data=cand_data,
        cand_stubs=cand_stubs,
    )

    try:
        static_callees = _scan_static_callees(ref_code, ref_vram, ref_thumb, relocs or [])
        if ext_callees:
            for addr, thumb_flag in ext_callees.items():
                static_callees.setdefault(addr & ~1, thumb_flag)
        for addr, thumb_flag in static_callees.items():
            sb_ref.patch_rom_stub(addr, thumb_flag)
            sb_cand.patch_rom_stub(addr, thumb_flag)

        done = 0
        discoveries = 0
        for seed in range(max(1, num_trials)):
            if seed > 0 and (time.monotonic() - t0) >= timeout_s:
                break
            args = _gen_fuzz_args(eff_args, seed)
            while True:
                t_ref = sb_ref.run(ref_vram, ref_thumb, seed, args)
                t_cand = sb_cand.run(CAND_CODE_BASE, cand_thumb, seed, args)
                disc = t_ref.discovered_stub or t_cand.discovered_stub
                if disc is not None:
                    discoveries += 1
                    if discoveries > 12:
                        return (
                            f"SEMANTIC VERIFICATION INCONCLUSIVE after {done} trials: "
                            f"too many indirect ROM calls (last at 0x{disc[0]:08x})."
                        )
                    sb_ref.patch_rom_stub(disc[0], disc[1])
                    sb_cand.patch_rom_stub(disc[0], disc[1])
                    continue
                break

            done += 1
            if (mismatch := _compare_traces(seed, args, t_ref, t_cand, eff_void, len(eff_args))) is not None:
                return mismatch
    finally:
        sb_ref.close()
        sb_cand.close()

    elapsed_ms = max(1, round((time.monotonic() - t0) * 1000))
    arg_sig = ", ".join(eff_args) if eff_args else "void"
    ret_sig = "void" if eff_void else "word"
    return (
        f"SEMANTICALLY EQUIVALENT ({done}/{done} randomized trials, {elapsed_ms} ms, 0 divergences; "
        f"args=({arg_sig}), ret={ret_sig}).\n"
        "Logic matches the original ROM. Freeze control flow and arithmetic — focus only on agbcc syntax, "
        "variable declaration order, casts, and temp reuse to close the byte diff."
    )


def verify_elf_candidate(
    obj: bytes,
    name: str,
    target,
    symbols,
    rom: bytes,
    source: str,
    *,
    num_trials: int = 256,
) -> str:
    """Relocate a compiled ELF object for `name` and differentially fuzz it against `target`."""
    _require_unicorn()
    rel = relocate_candidate_elf(obj, name, target.vram, target.thumb, symbols)
    arg_types, is_void = infer_signature(source, name, target.code, target.thumb)
    return verify_gba_binaries(
        ref_code=target.code,
        ref_vram=target.vram,
        ref_thumb=target.thumb,
        cand_code=rel.code,
        cand_thumb=rel.thumb,
        rom=rom,
        cand_data=rel.data,
        cand_stubs=rel.stubs,
        ext_callees=rel.ext_callees,
        relocs=target.relocs,
        arg_types=arg_types,
        is_void=is_void,
        num_trials=num_trials,
    )
