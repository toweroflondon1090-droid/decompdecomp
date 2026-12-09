"""Tests for GBA Unicorn differential semantic verification, stagnation hints, and low-tier prompts."""

from __future__ import annotations

import json
import struct

import pytest

from decompnet import compiler, consoles
from decompnet.agents.api import api_tool_schemas
from decompnet.app import agents, tool_policy, tools
from decompnet.app.engine import RomNetwork
from decompnet.arch.arm import ArmTarget
from decompnet.consoles.gba import verify as gba_verify
from decompnet.rom.symbols import Symbol, SymbolTable

# Thumb-1: s32 take_damage(Entity *r0, s32 r1) { s32 hp = r0->hp - r1; if (hp < 0) hp = 0; r0->hp = hp; return hp; }
TAKE_DAMAGE_REF = bytes.fromhex(
    "10b5"  # push {r4, lr}
    "8268"  # ldr r2, [r0, #8]
    "521a"  # subs r2, r2, r1
    "002a"  # cmp r2, #0
    "00da"  # bge +0
    "0022"  # movs r2, #0
    "8260"  # str r2, [r0, #8]
    "101c"  # adds r0, r2, #0
    "10bd"  # pop {r4, pc}
)

# Different register allocation, extra callee-saved register, and stack spill (semantically identical).
TAKE_DAMAGE_CAND_EQ = bytes.fromhex(
    "30b5"  # push {r4, r5, lr}
    "84b0"  # sub sp, #16
    "8368"  # ldr r3, [r0, #8]
    "5b1a"  # subs r3, r3, r1
    "0093"  # str r3, [sp, #0]
    "009b"  # ldr r3, [sp, #0]
    "002b"  # cmp r3, #0
    "00da"  # bge +0
    "0023"  # movs r3, #0
    "8360"  # str r3, [r0, #8]
    "181c"  # adds r0, r3, #0
    "04b0"  # add sp, #16
    "30bd"  # pop {r4, r5, pc}
)

# Buggy variant: clamps to 1 instead of 0 when hp < 0.
TAKE_DAMAGE_CAND_BUG = bytes.fromhex(
    "10b5"  # push {r4, lr}
    "8268"  # ldr r2, [r0, #8]
    "521a"  # subs r2, r2, r1
    "002a"  # cmp r2, #0
    "00da"  # bge +0
    "0122"  # movs r2, #1  <-- bug!
    "8260"  # str r2, [r0, #8]
    "101c"  # adds r0, r2, #0
    "10bd"  # pop {r4, pc}
)


def _encode_thumb_bl(pc: int, target: int) -> bytes:
    off = (target & ~1) - (pc + 4)
    return struct.pack("<HH", 0xF000 | ((off >> 12) & 0x7FF), 0xF800 | ((off >> 1) & 0x7FF))


def _build_minimal_arm_elf(
    func_name: str,
    code: bytes,
    rodata: bytes,
    ext_name: str,
    bl_off: int,
    rodata_abs_off: int,
) -> bytes:
    """Build a minimal little-endian 32-bit ARM ET_REL ELF with .text, .rodata, .rel.text, .symtab, .strtab."""
    shstrtab = bytearray(b"\x00")
    strtab = bytearray(b"\x00")

    def add_str(buf: bytearray, s: str) -> int:
        idx = len(buf)
        buf.extend(s.encode("ascii") + b"\x00")
        return idx

    sh_text = add_str(shstrtab, ".text")
    sh_rodata = add_str(shstrtab, ".rodata")
    sh_rel = add_str(shstrtab, ".rel.text")
    sh_sym = add_str(shstrtab, ".symtab")
    sh_str = add_str(shstrtab, ".strtab")
    sh_shstr = add_str(shstrtab, ".shstrtab")

    st_func = add_str(strtab, func_name)
    st_ext = add_str(strtab, ext_name)

    # Symbols: 0=NULL, 1=SECTION .rodata (idx 2), 2=GLOBAL func (idx 1, val=1 Thumb), 3=GLOBAL ext (UNDEF)
    sym_fmt = "<IIIBBH"
    syms = b"".join([
        struct.pack(sym_fmt, 0, 0, 0, 0, 0, 0),
        struct.pack(sym_fmt, 0, 0, 0, 0x03, 0, 2),                       # STT_SECTION (.rodata = sec 2)
        struct.pack(sym_fmt, st_func, 1, len(code), 0x12, 0, 1),          # STB_GLOBAL | STT_FUNC (.text = sec 1)
        struct.pack(sym_fmt, st_ext, 0, 0, 0x10, 0, 0),                   # STB_GLOBAL (SHN_UNDEF)
    ])

    # Relocations on .text: R_ARM_THM_CALL (10) -> sym 3; R_ARM_ABS32 (2) -> sym 1 (.rodata)
    rel_text = b"".join([
        struct.pack("<II", bl_off, (3 << 8) | 10),
        struct.pack("<II", rodata_abs_off, (1 << 8) | 2),
    ])

    sections_data = [
        b"",
        code,
        rodata,
        rel_text,
        syms,
        bytes(strtab),
        bytes(shstrtab),
    ]

    ehdr_size = 52
    offsets = []
    cur = ehdr_size
    body = bytearray()
    for data in sections_data[1:]:
        while cur % 4:
            body.append(0)
            cur += 1
        offsets.append(cur)
        body.extend(data)
        cur += len(data)
    while cur % 4:
        body.append(0)
        cur += 1
    shoff = cur

    # Section headers: null, .text, .rodata, .rel.text, .symtab, .strtab, .shstrtab
    shdr_fmt = "<IIIIIIIIII"
    shdrs = [
        struct.pack(shdr_fmt, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        struct.pack(shdr_fmt, sh_text, 1, 6, 0, offsets[0], len(code), 0, 0, 4, 0),          # SHT_PROGBITS AX
        struct.pack(shdr_fmt, sh_rodata, 1, 2, 0, offsets[1], len(rodata), 0, 0, 4, 0),      # SHT_PROGBITS A
        struct.pack(shdr_fmt, sh_rel, 9, 0, 0, offsets[2], len(rel_text), 4, 1, 4, 8),       # SHT_REL -> sym 4, info 1
        struct.pack(shdr_fmt, sh_sym, 2, 0, 0, offsets[3], len(syms), 5, 2, 4, 16),          # SHT_SYMTAB -> str 5, local=2
        struct.pack(shdr_fmt, sh_str, 3, 0, 0, offsets[4], len(strtab), 0, 0, 1, 0),         # SHT_STRTAB
        struct.pack(shdr_fmt, sh_shstr, 3, 0, 0, offsets[5], len(shstrtab), 0, 0, 1, 0),     # SHT_STRTAB
    ]
    ehdr = struct.pack(
        "<16sHHIIIIIHHHHHH",
        b"\x7fELF\x01\x01\x01" + b"\x00" * 9,
        1, 40, 1, 0, 0, shoff, 0, ehdr_size, 0, 0, 40, len(shdrs), 6,
    )
    return ehdr + bytes(body) + b"".join(shdrs)


def test_unicorn_thumb1_equivalent_vs_divergent():
    rom = bytearray(0x1000)
    rom[0x100:0x100 + len(TAKE_DAMAGE_REF)] = TAKE_DAMAGE_REF

    ok = gba_verify.verify_gba_binaries(
        ref_code=TAKE_DAMAGE_REF,
        ref_vram=0x08000100,
        ref_thumb=True,
        cand_code=TAKE_DAMAGE_CAND_EQ,
        cand_thumb=True,
        rom=bytes(rom),
        arg_types=["ptr", "int"],
        is_void=False,
        num_trials=40,
    )
    assert ok.startswith("SEMANTICALLY EQUIVALENT (40/40")

    bad = gba_verify.verify_gba_binaries(
        ref_code=TAKE_DAMAGE_REF,
        ref_vram=0x08000100,
        ref_thumb=True,
        cand_code=TAKE_DAMAGE_CAND_BUG,
        cand_thumb=True,
        rom=bytes(rom),
        arg_types=["ptr", "int"],
        is_void=False,
        num_trials=40,
    )
    assert bad.startswith("SEMANTIC DIVERGENCE on trial ")
    assert "return r0 ref=" in bad


def test_unicorn_arm_mode_and_void_return():
    # ARM: return r0 + r1 (e0800001 e12fff1e) vs r0 + r1 with scratch r0 difference ignored when void
    ref_arm = bytes.fromhex("010080e0" "1eff2fe1")   # add r0, r0, r1; bx lr
    cand_arm = bytes.fromhex("000081e0" "1eff2fe1")  # add r0, r1, r0; bx lr
    res = gba_verify.verify_gba_binaries(
        ref_code=ref_arm,
        ref_vram=0x08000200,
        ref_thumb=False,
        cand_code=cand_arm,
        cand_thumb=False,
        arg_types=["int", "int"],
        is_void=False,
        num_trials=32,
    )
    assert res.startswith("SEMANTICALLY EQUIVALENT (32/32")

    # Different r0 return, but is_void=True ignores r0 scratch value.
    diff_r0_arm = bytes.fromhex("7b00a0e3" "1eff2fe1")  # mov r0, #0x7b; bx lr
    void_res = gba_verify.verify_gba_binaries(
        ref_code=ref_arm,
        ref_vram=0x08000200,
        ref_thumb=False,
        cand_code=diff_r0_arm,
        cand_thumb=False,
        arg_types=["int", "int"],
        is_void=True,
        num_trials=16,
    )
    assert void_res.startswith("SEMANTICALLY EQUIVALENT")


def test_unicorn_bios_swi_and_iwram_and_rom_literal():
    # Thumb: r0 = swi #6 (Div(r0, r1)) + 1; store into IWRAM 0x03000100; return r0
    # 06 df       swi #6
    # 01 30       adds r0, #1
    # 01 49       ldr r1, [pc, #4]  (at addr+4 = 0x08000104 -> ((pc+4)&~3)+4 = 0x0800010c, offset +12)
    # 08 60       str r0, [r1]
    # 70 47       bx lr
    # c0 46       nop (align literal pool to 4 bytes)
    # 00 01 00 03 .word 0x03000100
    ref_code = bytes.fromhex("06df" "0130" "0149" "0860" "7047" "c046" "00010003")
    # Candidate uses r2 for address (at +2: ((0x02+4)&~3)+8 = +12) and different instruction order before store
    cand_code = bytes.fromhex("06df" "024a" "0130" "1060" "7047" "c046" "00010003")
    rom = bytearray(0x400)
    rom[0x100:0x100 + len(ref_code)] = ref_code

    ok = gba_verify.verify_gba_binaries(
        ref_code=ref_code,
        ref_vram=0x08000100,
        ref_thumb=True,
        cand_code=cand_code,
        cand_thumb=True,
        rom=bytes(rom),
        arg_types=["int", "int"],
        is_void=False,
        num_trials=40,
    )
    assert ok.startswith("SEMANTICALLY EQUIVALENT (40/40")

    # Wrong store address (0x03000104 instead of 0x03000100) triggers IWRAM dirty-page mismatch
    bad_addr = bytes.fromhex("06df" "024a" "0130" "1060" "7047" "c046" "04010003")
    bad = gba_verify.verify_gba_binaries(
        ref_code=ref_code,
        ref_vram=0x08000100,
        ref_thumb=True,
        cand_code=bad_addr,
        cand_thumb=True,
        rom=bytes(rom),
        arg_types=["int", "int"],
        is_void=False,
        num_trials=40,
    )
    assert bad.startswith("SEMANTIC DIVERGENCE")
    assert "memory mismatch at 0x030001" in bad


def test_unicorn_external_call_stubs_and_elf_relocation():
    # Reference at 0x08000100: push {lr}; adds r0, #1; bl 0x08000300; adds r0, #5; pop {pc}
    # ROM lookup word at 0x08000400 = 0x11223344; cand reads from its own .rodata section instead (same value).
    ref_bl = _encode_thumb_bl(0x08000104, 0x08000300)
    ref_code = bytes.fromhex("00b5" "0130") + ref_bl + bytes.fromhex("0249" "0968" "4018" "00bd" "00040008")
    # Check pc-relative offset for ldr r1, [pc, #8]: insn at +8 (0x08000108), (pc+4)&~3 = 0x0800010C, +8 = 0x08000114 -> +20? Wait:
    # Let's place literal at +16: insn at +8 (0x08000108), (pc+4)&~3 = 0x0800010C, disp=4 -> 0x08000110 (offset +16).
    # +0: 00b5 (2)
    # +2: 0130 (2)
    # +4: ref_bl (4)
    # +8: 0149 ldr r1, [pc, #4] -> loads from 0x08000110 (+16)
    # +10: 0968 ldr r1, [r1]
    # +12: 4018 adds r0, r0, r1
    # +14: 00bd pop {pc}
    # +16: 00040008 (.word 0x08000400)
    ref_code = bytes.fromhex("00b5" "0130") + ref_bl + bytes.fromhex("0149" "0968" "4018" "00bd" "00040008")
    rom = bytearray(0x600)
    rom[0x100:0x100 + len(ref_code)] = ref_code
    rom[0x400:0x404] = struct.pack("<I", 0x0000002A)

    # Candidate ELF has an extra nop at +2 shifting bl and rodata pointer offsets!
    cand_code = bytes.fromhex(
        "00b5"        # +0: push {lr}
        "c046"        # +2: nop (shifts offsets compared to ref!)
        "0130"        # +4: adds r0, #1
        "fffffeff"    # +6: bl placeholder (relocated via R_ARM_THM_CALL)
        "0149"        # +10: ldr r1, [pc, #4] -> (0x0a+4)&~3 = 0x0c, +4 = 0x10 (+16 wait: 0x0c+4=0x10! Wait: +10, +12, +14, +16!)
        "0968"        # +12: ldr r1, [r1]
        "4018"        # +14: adds r0, r0, r1
        "00bd"        # +16: pop {pc}
        "c046"        # +18: align padding
        "00000000"    # +20: .word .rodata (relocated via R_ARM_ABS32)
    )
    # Fix literal disp: insn at +10 -> (10 + 4) & ~3 = 12; 20 - 12 = 8 -> imm8 = 2 (`02 49`).
    cand_code = bytes.fromhex(
        "00b5" "c046" "0130" "fffffeff" "0249" "0968" "4018" "00bd" "c046" "00000000"
    )
    rodata = struct.pack("<I", 0x0000002A)
    elf_bytes = _build_minimal_arm_elf("my_func", cand_code, rodata, "helper_fn", bl_off=6, rodata_abs_off=20)
    syms = SymbolTable([Symbol("helper_fn", 0x08000300, 16, "func")])
    target = ArmTarget("my_func", 0x08000100, ref_code, True, [])

    res = gba_verify.verify_elf_candidate(
        elf_bytes,
        "my_func",
        target,
        syms,
        bytes(rom),
        "s32 my_func(s32 a) { return helper_fn(a + 1) + 42; }",
        num_trials=24,
    )
    assert res.startswith("SEMANTICALLY EQUIVALENT (24/24")

    # Different rodata value causes divergence even though call trace matches
    bad_elf = _build_minimal_arm_elf("my_func", cand_code, struct.pack("<I", 99), "helper_fn", bl_off=6, rodata_abs_off=20)
    bad = gba_verify.verify_elf_candidate(
        bad_elf,
        "my_func",
        target,
        syms,
        bytes(rom),
        "s32 my_func(s32 a) { return helper_fn(a + 1) + 99; }",
        num_trials=24,
    )
    assert bad.startswith("SEMANTIC DIVERGENCE")
    assert "return r0" in bad


def test_verify_semantics_tool_gating_and_api_schema_parity(tmp_path):
    gba_tools = tools.tool_names(False, consoles.get("gba"))
    assert "verify_semantics" in gba_tools
    assert {t["function"]["name"] for t in api_tool_schemas(fork=False, names=gba_tools)} == set(gba_tools)

    for platform in ("n64", "ps2", "ps1", "psp"):
        assert "verify_semantics" not in tools.tool_names(False, consoles.get(platform))
    for platform in ("gc", "wii", "nds", "pc"):
        assert "verify_semantics" not in tools.tool_names(True, consoles.get(platform))

    # Calling verify_semantics on a non-GBA ROM project returns a clean message without traceback
    net = RomNetwork(tmp_path / "app.db", tmp_path / "ws")
    with net.store.tx() as db:
        db.execute(
            "INSERT INTO projects(slug,name,description,arch,big_endian,root,config) VALUES(?,?,?,?,?,?,?)",
            ("rom", "ROM", "", "mips", 1, str(tmp_path), json.dumps({"kind": "rom", "platform": "n64"})),
        )
    agent, _ = net.local_agent("helper")
    msg = tools.call(net, agent, "rom", "verify_semantics", {"function": "f", "source": "void f(void) {}"})
    assert msg.startswith("error: verify_semantics isn't offered in Nintendo 64 projects")
    assert "Traceback" not in msg


def test_compile_and_diff_adds_stagnation_hint_on_gba_only(tmp_path, monkeypatch):
    net = RomNetwork(tmp_path / "app.db", tmp_path / "ws")
    root = tmp_path / "ws" / "gba"
    root.mkdir(parents=True)
    rom = bytearray(0x400)
    rom[0x100:0x100 + len(TAKE_DAMAGE_REF)] = TAKE_DAMAGE_REF
    (root / "rom.gba").write_bytes(rom)
    cfg = {
        "kind": "rom",
        "platform": "gba",
        "big_endian": False,
        "gp": 0,
        "compiler": {"toolchain": "agbcc", "flags": ["-O2"]},
        "rom": {"file": "rom.gba"},
        "segments": [{"name": "rom", "rom_start": 0, "rom_end": len(rom), "vram": 0x08000000}],
    }
    with net.store.tx() as db:
        cur = db.execute(
            "INSERT INTO projects(slug,name,description,arch,big_endian,root,config) VALUES(?,?,?,?,?,?,?)",
            ("gba", "GBA", "", "arm", 0, str(root), json.dumps(cfg)),
        )
        pid = cur.lastrowid
        db.execute(
            "INSERT INTO functions(project_id,name,vram,rom_offset,size,unit,asm,target,n_insns,relocs,meta) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (pid, "take_damage", 0x08000100, 0x100, len(TAKE_DAMAGE_REF), "rom", "", TAKE_DAMAGE_REF, 9, "[]",
             json.dumps({"thumb": True})),
        )
        db.execute(
            "INSERT INTO context_versions(project_id,version,header,agent_id,message,created_at) VALUES(?,?,?,?,?,?)",
            (pid, 1, "", None, "init", 0),
        )

    from decompnet.elfobj import FunctionObj

    # Mock compiler + evaluator to return a 75% match (score 250 / max_score 1000 -> ~75%)
    monkeypatch.setattr(net, "_compile", lambda proj, hdr, src, fn: compiler.CompileResult(True, b"fake_elf", ""))
    cand_obj = FunctionObj("take_damage", "thumb", False, TAKE_DAMAGE_CAND_BUG, [])
    monkeypatch.setattr(net, "_evaluate", lambda fn, proj, obj: (cand_obj, None, []))
    from decompnet import scoring
    monkeypatch.setattr(
        scoring,
        "diff",
        lambda target, cand: scoring.DiffResult(250, 1000, [(" ", "push {r4, lr}", "push {r4, lr}"), ("|", "movs r2, #0", "movs r2, #1")], False),
    )

    agent, _ = net.local_agent("helper-1")
    net.claim(agent, "gba", "take_damage")

    # 1st compile improves from None -> 250 (no_better = 0): no stagnation hint yet.
    r1 = net.attempt(agent, "take_damage", "int take_damage(int a) { return 1; }", "gba")
    assert "verify_semantics(" not in r1["text"]

    # 2nd compile does not beat best (no_better = 1): still < 2.
    r2 = net.attempt(agent, "take_damage", "int take_damage(int a) { return 2; }", "gba")
    assert "verify_semantics(" not in r2["text"]

    # 3rd compile does not beat best (no_better = 2) at 75.0% -> stagnation hint appears!
    r3 = net.attempt(agent, "take_damage", "int take_damage(int a) { return 3; }", "gba")
    assert "verify_semantics(function=\"take_damage\"" in r3["text"]
    assert "75.0%" in r3["text"]

    # If verify_semantics is disabled via tool_policy, no hint is emitted.
    tool_policy.set_global(net, "verify_semantics", False)
    r4 = net.attempt(agent, "take_damage", "int take_damage(int a) { return 4; }", "gba")
    assert "verify_semantics(" not in r4["text"]


@pytest.mark.parametrize(
    "model,options,expected",
    [
        ("auto:low", {"base_url": "http://127.0.0.1:31415/v1"}, True),
        ("auto:high", {"base_url": "http://127.0.0.1:31415/v1"}, False),
        ("qwen2.5-coder:7b", {"preset": "ollama"}, True),
        ("local-model", {"preset": "llamacpp"}, True),
        ("gemini-2.5-flash", {}, True),
        ("claude-opus-5-5", {}, False),
        ("deepseek-chat", {}, False),
    ],
)
def test_is_low_tier_model_classification(model, options, expected):
    assert tools.is_low_tier_model(model, options) is expected


def test_gba_prompt_adapts_for_auto_low_vs_auto_high(tmp_path, monkeypatch):
    net = RomNetwork(tmp_path / "app.db", tmp_path / "ws")
    with net.store.tx() as db:
        db.execute(
            "INSERT INTO projects(slug,name,description,arch,big_endian,root,config) VALUES(?,?,?,?,?,?,?)",
            ("gba", "GBA", "", "arm", 0, str(tmp_path), json.dumps({"kind": "rom", "platform": "gba"})),
        )
    manager = agents.Manager(net, tmp_path, "http://127.0.0.1:1/mcp")
    monkeypatch.setattr(
        net,
        "overview",
        lambda slug: {"kind": "rom", "title": "GBA Game", "platform": "gba", "compiler": {"toolchain": "agbcc"}},
    )

    low_s = agents.Session(
        "1", "api", "API #1", "gba", "api-1",
        {"model": "auto:low", "base_url": "http://127.0.0.1:31415/v1"},
    )
    low_prompt = manager._prompt(low_s)
    assert "Structured micro-step loop for tricky functions" in low_prompt
    assert "verify_semantics(function, source)" in low_prompt

    high_s = agents.Session(
        "2", "api", "API #2", "gba", "api-2",
        {"model": "auto:high", "base_url": "http://127.0.0.1:31415/v1"},
    )
    high_prompt = manager._prompt(high_s)
    assert "Structured micro-step loop for tricky functions" not in high_prompt
    assert "verify_semantics(function, source)" in high_prompt

    # N64 should not get GBA verify_semantics guidance at all.
    monkeypatch.setattr(
        net,
        "overview",
        lambda slug: {"kind": "rom", "title": "N64 Game", "platform": "n64", "compiler": {"toolchain": "gcc-2.7.2-kmc"}},
    )
    assert "verify_semantics" not in manager._prompt(low_s)
