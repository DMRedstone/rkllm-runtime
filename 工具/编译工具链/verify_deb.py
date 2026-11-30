#!/usr/bin/env python3
"""Structural validator for the generated .deb (a lintian stand-in for hosts
without dpkg tooling). Re-reads the ar container and both tar members and
reports everything a reviewer would look at before installing on a board."""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import io
import lzma
import platform
import posixpath
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 视觉编码器（A2/A6）：libimgenc.so 的 ELF 自检。
# verify_deb 在 x86 主机上跑（无 qemu），不能依赖 ldd 解析 aarch64 的动态库；
# 因此直接解析 ELF 的 PT_DYNAMIC/DT_NEEDED 做静态等价检查，只有在
# platform.machine()==aarch64（板端或原生 CI）时才额外跑 ldd 查 "not found"。
IMGENCLIB_REL = "usr/lib/%(package)s/libimgenc.so"
ELF_MACHINE_AARCH64 = 183
# 允许出现在 DT_NEEDED 里的系统库 / 同包私有库（静态链接 OpenCV 后不应再有
# libopencv_*）。列表按实测（libimgenc.so 只依赖 librknnrt + libstdc++/libc/
# libm/libgcc_s）。
ELF_ALLOWED_NEEDED = {
    "librknnrt.so", "libstdc++.so.6", "libm.so.6", "libgcc_s.so.1",
    "libc.so.6", "libpthread.so.0", "libdl.so.2", "librt.so.1",
    "ld-linux-aarch64.so.1", "libz.so.1",
}

VALID_SECTIONS = {"libs", "devel", "utils", "misc", "doc", "python", "science"}
REQUIRED_FIELDS = ["Package", "Version", "Architecture", "Maintainer",
                   "Homepage", "Description"]
# 本包由本仓库维护，Homepage 必须指向它而非上游 airockchip/rknn-llm——
# 早期版本漏改，`apt show` 直接暴露给了运维。
EXPECTED_HOMEPAGE = "https://github.com/DMRedstone/rkllm-runtime"
KNOWN_MANDATORY_TREE = ["usr", "usr/share", "usr/share/doc", "usr/bin", "etc"]

# Declared in DEBIAN/conffiles: dpkg keeps local edits of this file across an
# upgrade, and only deletes it on purge - which is why postrm has to unlink it
# explicitly for `remove` as well.
SERVER_DEFAULTS = "/etc/default/rkllm-server"
SERVER_DROPIN_DIR = "/etc/default/rkllm-server.d"
SERVER_DROPIN = SERVER_DROPIN_DIR + "/10-model.conf"
SERVER_EXAMPLE = "/etc/default/rkllm-server-example"
CONFFILE_PATHS = (SERVER_DEFAULTS, SERVER_DROPIN)

results: list[tuple[str, str, str]] = []   # (level, check, message)


def record(level: str, check: str, message: str = "") -> None:
    results.append((level, check, message))


def fail(check: str, message: str) -> None:
    record("FAIL", check, message)


def ok(check: str, message: str = "") -> None:
    record("PASS", check, message)


def warn(check: str, message: str) -> None:
    record("WARN", check, message)


# ---------------------------------------------------------------- 维护脚本策略
# postinst/postrm 的"残留风险"检查允许两类**设计明确要求**的例外：
#   1. postinst 用系统 pip 安装 sherpa-onnx（待办事项 §3.3/§3.4.2：apt 无该包，
#      只能 pip；固定版本 + PEP 668 变量 + 装后 import 校验）；
#   2. postrm 卸载时清理 pip 装到 /usr/local/lib/python3/dist-packages 的
#      sherpa_onnx 目录（不在 dpkg 清单里，不清理会残留）。
# 其它任何 pip install / rm -rf 仍然 FAIL——不能把"允许"放宽成任意命令。
SANCTIONED_PIP_INSTALL_RE = re.compile(
    r"PIP_BREAK_SYSTEM_PACKAGES=1\s+python3\s+-m\s+pip\s+install\b")
SANCTIONED_POSTRM_RM_RE = re.compile(r'"\$site"/sherpa_onnx')


def residue_risks(script: str, code: str) -> list[str]:
    """检查维护脚本里的危险操作（按上面的例外策略），返回问题列表。"""
    issues: list[str] = []
    joined = code.replace("\\\n", " ")
    lines = [line.strip() for line in joined.splitlines() if line.strip()]
    for risky in ("rm -rf", "rm -fr", "mkdir -p /usr", "> /etc/", "useradd",
                  "apt-get", "curl ", "wget "):
        hits = [line for line in lines if risky in line.lower()]
        if not hits:
            continue
        if script == "./postrm" and risky in ("rm -rf", "rm -fr"):
            bad = [line for line in hits if not SANCTIONED_POSTRM_RM_RE.search(line)]
            if bad:
                issues.append(f"contains {risky!r} outside the sanctioned "
                              f"sherpa-onnx cleanup: {bad[0][:80]}")
            continue
        issues.append(f"contains {risky!r}")
    for line in lines:
        # echo/printf 只是给运维看的提示文案（会提到 pip install / rm 等词），
        # 不是可执行语句；真正的命令才检查。
        if re.match(r"^(echo|printf)\b", line):
            continue
        if "pip install" not in line and "pip3 install" not in line:
            continue
        if script != "./postinst":
            issues.append("pip install outside postinst: %s" % line[:80])
            continue
        if not SANCTIONED_PIP_INSTALL_RE.search(line):
            issues.append("unsanctioned pip install (must be "
                          "PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install): "
                          + line[:80])
            continue
        if "--no-cache-dir" not in line:
            issues.append("pip install without --no-cache-dir: " + line[:80])
        if "sherpa-onnx==" not in line and "--no-index" not in line:
            issues.append("pip install not version-pinned: " + line[:80])
    if script == "./postinst" and SANCTIONED_PIP_INSTALL_RE.search(joined):
        if "import sherpa_onnx" not in joined:
            issues.append("pip-installed ASR dependency is not import-verified")
    return issues


# ---------------------------------------------------------------- ELF 检查
def parse_elf_dynamic(data: bytes) -> dict | None:
    """最小 ELF64-LE 解析：返回 {machine, type, needed[]}，失败返回 None。

    只解析 libimgenc.so 需要的字段——不引入 pyelftools 依赖（verify_deb 一直
    是纯 stdlib）。
    """
    if len(data) < 64 or data[:4] != b"\x7fELF":
        return None
    if data[4] != 2 or data[5] != 1:        # 64-bit, little-endian
        return None
    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize = struct.unpack_from("<H", data, 54)[0]
    e_phnum = struct.unpack_from("<H", data, 56)[0]
    if e_phentsize < 56 or e_phoff + e_phnum * e_phentsize > len(data):
        return None
    phdrs = []
    for index in range(e_phnum):
        offset = e_phoff + index * e_phentsize
        p_type, _flags, p_offset, p_vaddr, _paddr, p_filesz, _memsz, _align = \
            struct.unpack_from("<IIQQQQQQ", data, offset)
        phdrs.append((p_type, p_offset, p_vaddr, p_filesz))
    dynamic = next((entry for entry in phdrs if entry[0] == 2), None)  # PT_DYNAMIC
    if dynamic is None:
        return None
    entries = []
    offset = dynamic[1]
    while offset + 16 <= len(data):
        tag, value = struct.unpack_from("<qQ", data, offset)
        offset += 16
        if tag == 0:
            break
        entries.append((tag, value))
    needed_offsets = [value for tag, value in entries if tag == 1]     # DT_NEEDED
    strtab_vaddr = next((value for tag, value in entries if tag == 5), None)
    if not needed_offsets or strtab_vaddr is None:
        return {"machine": e_machine, "type": e_type, "needed": []}
    strtab_offset = None
    for p_type, p_offset, p_vaddr, p_filesz in phdrs:
        if p_type == 1 and p_vaddr <= strtab_vaddr < p_vaddr + p_filesz:  # PT_LOAD
            strtab_offset = p_offset + (strtab_vaddr - p_vaddr)
            break
    if strtab_offset is None:
        return None
    needed = []
    for rel in needed_offsets:
        start = strtab_offset + rel
        end = data.find(b"\0", start)
        if start >= len(data) or end < 0:
            return None
        needed.append(data[start:end].decode("ascii", "replace"))
    return {"machine": e_machine, "type": e_type, "needed": needed}


def ldd_not_found(data: bytes) -> list[str] | None:
    """在 aarch64 主机上真正跑 ldd；其它架构返回 None（用 ELF 静态检查代替）。"""
    if platform.machine() not in ("aarch64", "arm64"):
        return None
    ldd = shutil.which("ldd")
    if not ldd:
        return None
    handle = tempfile.NamedTemporaryFile(prefix="verify-imgenc-", suffix=".so",
                                         delete=False)
    try:
        handle.write(data)
        handle.close()
        Path(handle.name).chmod(0o755)
        proc = subprocess.run([ldd, handle.name], capture_output=True,
                              text=True, timeout=30)
        missing = []
        for line in (proc.stdout or "").splitlines():
            if "not found" in line:
                missing.append(line.strip())
        return missing
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        try:
            Path(handle.name).unlink()
        except OSError:
            pass


def check_imgenc(regulars: dict, tf, package: str) -> None:
    """视觉编码器 libimgenc.so：存在、ELF 架构/类型、静态链接、无 not found。"""
    rel = IMGENCLIB_REL % {"package": package}
    if rel not in regulars:
        fail("imgenc shipped", f"/{rel} 缺失（视觉多模态不可用；"
                               "make_deb 需先 build_imgenc.sh 且不能 --skip-imgenc）")
        return
    ok("imgenc shipped", f"/{rel}")
    member = regulars[rel]
    if member.mode & 0o777 != 0o755:
        fail("imgenc mode", f"{oct(member.mode & 0o777)} != 0755")
    else:
        ok("imgenc mode", "0755")
    data = tf.extractfile(member).read()
    if len(data) < 1024 * 1024:
        warn("imgenc size", f"{len(data)} bytes 偏小（静态 OpenCV 产物通常 >3 MB）")
    info = parse_elf_dynamic(data)
    if info is None:
        fail("imgenc ELF", "不是可解析的 ELF64-LE 动态库")
        return
    if info["machine"] != ELF_MACHINE_AARCH64:
        fail("imgenc ELF", f"machine={info['machine']}，期望 AArch64({ELF_MACHINE_AARCH64})")
    elif info["type"] != 3:                 # ET_DYN
        fail("imgenc ELF", f"e_type={info['type']}，期望 ET_DYN(3)")
    else:
        ok("imgenc ELF", "AArch64 ET_DYN")
    needed = list(info["needed"])
    unexpected = [name for name in needed if name not in ELF_ALLOWED_NEEDED]
    if unexpected:
        fail("imgenc NEEDED", "非预期动态依赖：%s" % unexpected[:6])
    else:
        ok("imgenc NEEDED", "仅系统库 + librknnrt.so：%s" % ", ".join(needed))
    opencv = [name for name in needed if "opencv" in name]
    if opencv:
        fail("imgenc static link", "OpenCV 未静态链接：%s" % opencv)
    else:
        ok("imgenc static link", "DT_NEEDED 不含 libopencv_*（3.4.5 已静态链接）")
    missing = ldd_not_found(data)
    if missing is None:
        record("INFO", "imgenc ldd",
               "跳过运行时 ldd（非 aarch64 主机）；已用 DT_NEEDED 静态核对")
    elif missing:
        fail("imgenc ldd", "运行时依赖缺失：%s" % "; ".join(missing[:5]))
    else:
        ok("imgenc ldd", "ldd 无 not found")


# ---------------------------------------------------------------- changelog
# Debian changelog structure (Policy 4.4):
#
#     <package> (<version>) <distribution>; urgency=<level>
#
#       * change
#
#      -- Maintainer Name <email>  Day, DD Mon YYYY HH:MM:SS +ZZZZ
#
# dpkg only compares the *first* entry with control, so a history that renders
# to two identical versions (the 1.3.1-21 duplicate-@VERSION@ bug) still
# installs and then misleads every reviewer who reads the packaged changelog.
# The parser and validator below are shared with release_check.py: the template
# and the packaged changelog.Debian.gz are both checked with the same rules.
CHANGELOG_HEADER_RE = re.compile(
    r"^(?P<package>[a-z0-9][a-z0-9+.-]*) \((?P<version>[^()\s]+)\) "
    r"(?P<distribution>[^;]+); urgency=(?P<urgency>[a-z]+)$")
CHANGELOG_TRAILER_RE = re.compile(r"^ -- (?P<who>.+?)  (?P<date>\S.*)$")
CHANGELOG_EMAIL_RE = re.compile(r"<(?P<email>[^<>@\s]+@[^<>\s]+)>")
CHANGELOG_VERSION_RE = re.compile(
    r"^(?P<upstream>\d+(?:\.\d+)*)-(?P<revision>\d+)$")


@dataclass
class ChangelogEntry:
    """One changelog stanza, with the pieces the validators need."""

    header: str
    package: str
    version: str
    distribution: str
    urgency: str
    line_no: int                     # 1-based line of the version header
    blank_after_header: bool         # Debian wants a blank line after it
    body: list[str]                  # change lines (header/trailer stripped)
    trailer: str | None              # " -- Maintainer <email>  <date>"
    trailer_line_no: int | None


def parse_changelog(text: str) -> tuple[list[ChangelogEntry], list[str]]:
    """Split a Debian changelog into entries and structural problems.

    Tolerant by design: every malformed thing that can be named is returned as
    a problem string instead of raising, so both callers can report a batch.
    """
    entries: list[ChangelogEntry] = []
    problems: list[str] = []
    current: dict | None = None

    def finish() -> None:
        nonlocal current
        if current is None:
            return
        raw = current["lines"]                 # list[(line_no, text)]
        while raw and not raw[-1][1].strip():
            raw.pop()
        trailer = None
        trailer_line_no = None
        cut = len(raw)
        for index, (line_no, line) in enumerate(raw):
            if CHANGELOG_TRAILER_RE.match(line):
                if trailer is not None:
                    problems.append(
                        "entry %s: more than one maintainer/date trailer "
                        "(line %d)" % (current["version"], line_no))
                    break
                trailer, trailer_line_no, cut = line, line_no, index
                break
        if current["version"] == "@VERSION@":
            version_note = "@VERSION@ (unrendered template)"
        else:
            version_note = current["version"]
        after = [line for _, line in raw[cut + 1:] if line.strip()]
        if trailer is not None and after:
            problems.append(
                "entry %s: content after the maintainer/date trailer "
                "(line %d)" % (version_note, raw[cut + 1][0]))
        # A second trailer buried in the body is still a split mistake.
        for line_no, line in raw[:cut]:
            if CHANGELOG_TRAILER_RE.match(line):
                problems.append(
                    "entry %s: multiple ' -- ...' trailer lines (line %d)"
                    % (version_note, line_no))
                break
        raw = raw[:cut]
        blank_after_header = bool(raw) and not raw[0][1].strip()
        body = [line for _, line in (raw[1:] if blank_after_header else raw)]
        entries.append(ChangelogEntry(
            header=current["header"],
            package=current["package"],
            version=current["version"],
            distribution=current["distribution"],
            urgency=current["urgency"],
            line_no=current["line_no"],
            blank_after_header=blank_after_header,
            body=body,
            trailer=trailer,
            trailer_line_no=trailer_line_no,
        ))
        current = None

    for line_no, line in enumerate(text.splitlines(), start=1):
        match = CHANGELOG_HEADER_RE.match(line)
        if match:
            finish()
            current = {
                "header": line,
                "line_no": line_no,
                "package": match.group("package"),
                "version": match.group("version"),
                "distribution": match.group("distribution").strip(),
                "urgency": match.group("urgency"),
                "lines": [],
            }
        elif current is not None:
            current["lines"].append((line_no, line))
        elif line.strip():
            problems.append(
                "text before the first version header (line %d): %r"
                % (line_no, line[:70]))
    finish()
    if not entries:
        problems.append(
            "no version header found (expected "
            "'<package> (<version>) <distribution>; urgency=<level>')")
    return entries, problems


def _changelog_version_key(version: str):
    """(upstream tuple, revision int) so 1.3.1-9 < 1.3.1-10; None if unknown."""
    match = CHANGELOG_VERSION_RE.match(version)
    if not match:
        return None
    return (tuple(int(part) for part in match.group("upstream").split(".")),
            int(match.group("revision")))


def _debian_date(value: str):
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if parsed is None or parsed.tzinfo is None:
        return None
    return parsed


def validate_changelog(entries: list[ChangelogEntry], *,
                       expected_package: str | None = None,
                       expected_version: str | None = None) -> list[str]:
    """Check the parsed entries against the Debian changelog contract.

    Returns a list of human readables problems; empty means valid. This is the
    one implementation used by release_check.py (rendered template) and by the
    packaged-deb validation below, so both ends cannot drift apart.
    """
    problems: list[str] = []
    if not entries:
        return ["no changelog entries to validate"]

    for entry in entries:
        where = "entry %s (line %d)" % (entry.version, entry.line_no)
        if expected_package and entry.package != expected_package:
            problems.append("%s: package is %r, expected %r"
                            % (where, entry.package, expected_package))
        if not entry.distribution:
            problems.append("%s: empty distribution" % where)
        if not entry.blank_after_header:
            problems.append(
                "%s: the version header must be followed by a blank line" % where)
        if not any(line.strip() for line in entry.body):
            problems.append("%s: no change lines between header and trailer" % where)
        for line in entry.body:
            if not line.strip():
                continue
            if "\t" in line:
                problems.append("%s: tab character in a change line" % where)
                break
            if not line.startswith("  "):
                problems.append(
                    "%s: change line does not start with two spaces (%r)"
                    % (where, line[:70]))
                break
        if entry.version == "@VERSION@":
            problems.append(
                "%s: unrendered @VERSION@ header - the template must be "
                "substituted before packaging" % where)
        elif not CHANGELOG_VERSION_RE.match(entry.version):
            problems.append(
                "%s: version is not '<upstream>-<revision>' (%r)"
                % (where, entry.version))
        if entry.trailer is None:
            problems.append(
                "%s: missing the mandatory ' -- Maintainer <email>  <date>' "
                "trailer" % where)
            continue
        match = CHANGELOG_TRAILER_RE.match(entry.trailer)
        assert match is not None  # parse_changelog only records matching lines
        who = match.group("who").strip()
        date = match.group("date").strip()
        if not CHANGELOG_EMAIL_RE.search(who):
            problems.append(
                "%s: trailer maintainer has no '<email>' (%r)"
                % (where, who[:70]))
        if _debian_date(date) is None:
            problems.append(
                "%s: trailer date is not a Debian date (%r)"
                % (where, date[:70]))

    # 单调、无重复：版本序列必须严格递减，第一个条目就是当前版本。
    if expected_version is not None and entries[0].version != expected_version:
        problems.append(
            "top changelog version is %r, expected %r"
            % (entries[0].version, expected_version))
    seen: set[str] = set()
    previous_key = None
    previous_version = None
    for entry in entries:
        if entry.version in seen:
            problems.append(
                "duplicate changelog version %s (line %d)"
                % (entry.version, entry.line_no))
            continue
        seen.add(entry.version)
        key = _changelog_version_key(entry.version)
        if key is not None and previous_key is not None:
            if key >= previous_key:
                problems.append(
                    "version sequence is not strictly decreasing: %s (line %d) "
                    "appears after %s" % (entry.version, entry.line_no,
                                          previous_version))
        if key is not None:
            previous_key, previous_version = key, entry.version
    return problems


# ---------------------------------------------------------------- ar reading
def parse_ar(blob: bytes) -> dict[str, bytes]:
    if not blob.startswith(b"!<arch>\n"):
        fail("ar magic", "missing !<arch> header")
        return {}
    members: dict[str, bytes] = {}
    pos = 8
    while pos + 60 <= len(blob):
        header = blob[pos:pos + 60]
        if header[58:60] != b"`\n":
            fail("ar header", f"bad magic at offset {pos}")
            break
        name = header[0:16].decode("ascii", "replace").strip()
        try:
            size = int(header[48:58].decode("ascii").strip())
        except ValueError:
            fail("ar header", f"unparsable size for {name!r}")
            break
        payload = blob[pos + 60:pos + 60 + size]
        if len(payload) != size:
            fail("ar payload", f"{name}: truncated member")
        name = name.rstrip("/")
        members[name] = payload
        pos += 60 + size + (size % 2)
    trailing = blob[pos:]
    if trailing.strip(b"\n"):
        warn("ar trailing", f"{len(trailing)} bytes of unexpected trailing data")
    else:
        ok("ar trailing", "clean")
    return members


def read_tar_xz(payload: bytes, label: str):
    return tarfile.open(fileobj=io.BytesIO(payload), mode="r:xz")


# --------------------------------------------------------------------------
# conffile <-> code cross-check (2026-10-27 audit P1-3 / P2-7)
# --------------------------------------------------------------------------
def conffile_env_coverage(conffile_text: str, unit_text: str,
                          config_text: str, cli_texts) -> dict:
    """逐键核对 conffile 里的 `RKLLM_*` 与「代码真的会读它」是否一致。

    旧实现只从 unit/cli 文本里抓 5 个变量名（`option_default(` 正则在当前代码
    里零命中），死键完全看不见，还打印"documents all 5 parameters"。这里按
    三个方向真正逐键：

    - consumed：unit 脚本变量 + `config.LEGACY_ENV_MAP` 旧名 + `cli*.py` 的
      `_env_default/_env_flag/default(...)` 名 + `os.environ.get("RKLLM_*")` 字面量
      + `SCHEMA` 由 (section,name) 推导出的新式 env 名；
    - dead：conffile 文档化、但 consumed 里没有 → 该键是死键（P1-3 那一类）；
    - forward_missing：unit / 旧名 / CLI 环境变量这类"运维可见入口"没写进
      conffile；uncovered：这些入口没有 `#NAME=` 注释示例；
    - bad_targets：LEGACY_ENV_MAP 映射到的键名不在 SCHEMA 里（拼错即静默失效）。

    返回 dict：documented / consumed / forward / dead / forward_missing /
    bad_targets / uncovered。纯函数，便于端到端单测（不依赖 dpkg/板端）。
    """
    documented = {m.group(1) for m in re.finditer(
        r"^\s*#?\s*(RKLLM_[A-Z0-9_]+)=", conffile_text, re.M)}
    unit_vars = set(re.findall(r"\$\$?(RKLLM_[A-Z0-9_]+)", unit_text))

    legacy_pairs = {}
    # 必须从 `LEGACY_ENV_MAP: dict[...] = {` 这个赋值处切起：模块 docstring 里
    # 也提到了这个名字，直接 split("LEGACY_ENV_MAP") 会把 SCHEMA 之后的第一个
    # `{}`（_BY_SECTION）当成字典结尾，结果一个旧名都解析不到。
    map_match = re.search(
        r"LEGACY_ENV_MAP\s*:\s*dict\[[^\]]*\]\s*=\s*\{", config_text)
    if map_match:
        block = config_text[map_match.end():].split("\n}", 1)[0]
        legacy_pairs = dict(re.findall(
            r'"(RKLLM_[A-Z0-9_]+)"\s*:\s*"([a-z_0-9.]+)"', block))
    legacy = set(legacy_pairs)
    schema_keys = {"%s.%s" % (section, name) for section, name in re.findall(
        r'_k\("([a-z]+)", "([a-z_0-9]+)",', config_text)}
    schema_env = {("RKLLM_%s_%s" % (section, name)).upper()
                  for section, name in re.findall(
                      r'_k\("([a-z]+)", "([a-z_0-9]+)",', config_text)}
    bad_targets = sorted("%s -> %s" % (legacy_name, target)
                         for legacy_name, target in legacy_pairs.items()
                         if target not in schema_keys)

    env_names, os_env = set(), set()
    for text in cli_texts:
        env_names |= {"RKLLM_" + name for name in re.findall(
            r'(?:_env_default|_env_flag|(?<![\w.])default)\("([A-Z0-9_]+)"', text)}
        os_env |= set(re.findall(
            r'os\.environ\.get\("(RKLLM_[A-Z0-9_]+)"', text))

    consumed = unit_vars | legacy | env_names | os_env | schema_env
    forward = unit_vars | legacy | env_names
    return {
        "documented": documented,
        "consumed": consumed,
        "forward": forward,
        "dead": sorted(documented - consumed),
        "forward_missing": sorted(forward - documented),
        "bad_targets": bad_targets,
        "uncovered": sorted(v for v in forward if f"#{v}=" not in conffile_text),
    }


# ---------------------------------------------------------------- checks
def check_container(deb: Path) -> None:
    blob = deb.read_bytes()
    members = parse_ar(blob)
    for required, note in (("debian-binary", ""), ("control.tar.xz", ""), ("data.tar.xz", "")):
        if required in members:
            ok(f"ar member {required}", f"{len(members[required]):,} bytes")
        else:
            fail(f"ar member {required}", "absent")
    order = [n for n in members]
    if order[:3] != ["debian-binary", "control.tar.xz", "data.tar.xz"]:
        warn("ar member order", f"got {order}, canonical order is debian-binary/control/data")
    else:
        ok("ar member order", "debian-binary -> control -> data")
    binary = members.get("debian-binary")
    if binary == b"2.0\n":
        ok("debian-binary", "2.0")
    elif binary is not None:
        fail("debian-binary", f"expected b'2.0\\n', got {binary!r}")
    return members


def check_control(members: dict[str, bytes]) -> dict:
    if "control.tar.xz" not in members:
        fail("control.tar.xz", "missing")
        return {}
    with read_tar_xz(members["control.tar.xz"], "control") as tf:
        names = [m.name for m in tf.getmembers()]
        control_files = {}
        for m in tf.getmembers():
            control_files[m.name] = m
            if m.uid != 0 or m.gid != 0 or not (m.uname, m.gname) in (("root", "root"), ("", "")):
                fail("control ownership", f"{m.name}: {m.uid}:{m.gid} {m.uname}/{m.gname}")
        for expected in ("./conffiles", "./control", "./md5sums", "./postinst",
                         "./prerm", "./postrm"):
            if expected in names:
                ok(f"control member {expected}", "")
            else:
                fail(f"control member {expected}", "missing")
        for script in ("./postinst", "./prerm", "./postrm"):
            member = control_files.get(script)
            if member is None:
                continue
            if member.mode & 0o777 != 0o755:
                fail(f"{script} mode", f"{oct(member.mode & 0o777)}, must be 0755")
            else:
                ok(f"{script} mode", "0755")
            body = tf.extractfile(member).read().decode("utf-8", "replace")
            if not body.startswith("#!/"):
                fail(f"{script} shebang", "missing shebang")
            elif body.splitlines()[0] not in ("#!/bin/sh", "#!/bin/bash"):
                fail(f"{script} shebang", body.splitlines()[0])
            else:
                ok(f"{script} shebang", body.splitlines()[0])
            if "set -e" not in body:
                warn(f"{script} strictness", "no `set -e`")
            else:
                ok(f"{script} strictness", "set -e present")
            # scan executable statements only - comments may legitimately mention these
            code = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("#"))
            # 危险命令策略见 residue_risks()：postinst 的 sherpa-onnx pip 安装与
            # postrm 的 sherpa_onnx 目录清理是设计明确要求的两个例外。
            residue_issues = residue_risks(script, code)
            if residue_issues:
                fail(f"{script} residue risk", "; ".join(residue_issues[:3]))
            else:
                ok(f"{script} residue risk", "no filesystem mutation outside dpkg "
                                             "(sanctioned pip install/uninstall excepted)")
            # systemctl is acceptable only for refreshing caches, for stopping a
            # service before the package goes away, and for bouncing a service
            # the operator already started. Enabling or starting a unit would
            # create state dpkg cannot remove later, so those stay banned.
            allowed_verbs = ("daemon-reload", "daemon-reexec", "is-active",
                             "restart", "stop")
            seen_verbs = []
            for match in re.finditer(
                    r"systemctl\s+(?:--no-reload\s+|--quiet\s+|--no-pager\s+)?([a-z-]+)", code):
                verb = match.group(1)
                seen_verbs.append(verb)
                if verb not in allowed_verbs:
                    fail(f"{script} residue risk", f"systemctl {verb} is not allowed")
            if "restart" in seen_verbs and "is-active" not in seen_verbs:
                fail(f"{script} residue risk",
                     "systemctl restart without an is-active guard could start a service "
                     "the operator never started")
            # deb-systemd-helper is the standard way to *undo* an operator's
            # `systemctl enable`, which is exactly what we want on removal.
            if script == "./postrm":
                # dpkg keeps conffiles when a package is merely removed and only
                # deletes them on purge. This package promises that removing it
                # leaves nothing behind, so the file has to go on `remove` too.
                missing_rm = [p for p in CONFFILE_PATHS
                              if not re.search(r"^\s*rm\s+-f\s+" + re.escape(p) + r"\s*$",
                                               code, re.M)]
                if not missing_rm:
                    ok("postrm deletes the conffiles",
                       "%s are gone after remove, not only after purge"
                       % ", ".join(CONFFILE_PATHS))
                else:
                    fail("postrm deletes the conffiles",
                         "dpkg keeps conffiles on a plain remove and nothing deletes %s"
                         % missing_rm)

        control_member = control_files.get("./control")
        fields: dict[str, str] = {}
        if control_member is None:
            return {}
        raw = tf.extractfile(control_member).read()
        if b"\r\n" in raw:
            fail("control line endings", "CRLF detected")
        if not raw.endswith(b"\n") or raw.endswith(b"\n\n"):
            fail("control termination", "must end with exactly one trailing newline")
        else:
            ok("control termination", "single trailing newline")
        text = raw.decode("utf-8", "replace")
        current = None
        for line in text.splitlines():
            if line.startswith((" ", "\t")):
                if current is None:
                    fail("control syntax", "continuation line before any field")
                fields[current] += "\n" + line
                continue
            if not line.strip():
                fail("control syntax", "blank line inside control file")
                continue
            key, _, value = line.partition(":")
            key = key.strip()
            if key in fields:
                fail("control duplicate field", key)
            fields[key] = value.strip()
            current = key
        for field_name in REQUIRED_FIELDS:
            if field_name in fields and fields[field_name]:
                ok(f"control field {field_name}", fields[field_name].splitlines()[0][:70])
            else:
                fail(f"control field {field_name}", "missing or empty")
        if fields.get("Section") not in VALID_SECTIONS:
            warn("control field Section", f"{fields.get('Section')!r} is not a common section")
        if fields.get("Priority") not in {"required", "important", "standard", "optional", "extra"}:
            warn("control field Priority", f"{fields.get('Priority')!r}")
        version = fields.get("Version", "")
        if not re.fullmatch(r"\d[\w.+:~-]*", version):
            fail("control Version format", version)
        elif "-" not in version:
            warn("control Version", "no Debian revision suffix")
        else:
            ok("control Version", version)
        if fields.get("Architecture") not in {"all", "any", "amd64", "arm64", "armhf", "i386"}:
            fail("control Architecture", fields.get("Architecture", ""))
        else:
            ok("control Architecture", fields["Architecture"])
        description = fields.get("Description", "")
        body_lines = description.splitlines()
        if not body_lines or not body_lines[0].strip():
            fail("control Description", "empty synopsis")
        else:
            ok("control Description synopsis", body_lines[0])
        for line in body_lines[1:]:
            if line == " .":
                continue
            if not line.startswith(" "):
                fail("control Description", f"unindented continuation line {line[:40]!r}")
        depends = fields.get("Depends", "")
        for dep in [d.strip() for d in depends.split(",") if d.strip()]:
            # package name, optional :arch/:any qualifier, optional version clause
            if not re.fullmatch(r"[a-z0-9][a-z0-9+.-]*(:[a-z0-9]+)?( \(.*\))?", dep):
                fail("control Depends", f"malformed dependency {dep!r}")
        ok("control Depends", depends)
        # 语音（待办事项 §3.3/§3.4.1）：sherpa-onnx 只能 pip 安装，postinst 用
        # `python3 -m pip` 需要 python3-pip 声明，否则清洗过的系统上装到一半失败。
        dep_names = {part.split("(")[0].split(":")[0].strip()
                     for part in depends.split(",") if part.strip()}
        if "python3-pip" in dep_names:
            ok("control Depends python3-pip", "pip 可用（postinst 安装 sherpa-onnx）")
        else:
            fail("control Depends python3-pip",
                 "missing python3-pip: postinst 的 pip 安装会在干净系统上失败")
        homepage = fields.get("Homepage", "").strip()
        if homepage != EXPECTED_HOMEPAGE:
            fail("control Homepage",
                 f"{homepage!r} != {EXPECTED_HOMEPAGE!r} (must point at this repo)")
        else:
            ok("control Homepage", homepage)
        suggests = fields.get("Suggests", "")
        stale = [s.strip() for s in suggests.split(",")
                 if s.strip().startswith("python3-flask")]
        if stale:
            fail("control Suggests",
                 "python3-flask is a legacy-stack leftover; the service uses FastAPI")
        elif "ffmpeg" in suggests:
            ok("control Suggests", suggests + "（ffmpeg 用于非 wav 音频）")
        else:
            warn("control Suggests",
                 "no ffmpeg: 非 wav 音频输入将明确报错（设计 §3.3.3/B2 允许，"
                 "但建议保留）")
        md5_member = control_files.get("./md5sums")
        md5_map = {}
        if md5_member is not None:
            for line in tf.extractfile(md5_member).read().decode().splitlines():
                if not line.strip():
                    continue
                digest, _, path = line.partition("  ")
                md5_map[path] = digest
            ok("md5sums entries", f"{len(md5_map)} files")

        # ---- conffiles: the file dpkg must not overwrite on upgrade ---------
        conffiles: list[str] = []
        conffiles_member = control_files.get("./conffiles")
        if conffiles_member is None:
            fail("conffiles declared",
                 "no DEBIAN/conffiles: dpkg would replace every /etc file on upgrade")
        else:
            if conffiles_member.mode & 0o777 not in (0o644, 0o755):
                fail("conffiles mode", oct(conffiles_member.mode & 0o777))
            raw_conf = tf.extractfile(conffiles_member).read()
            if b"\r\n" in raw_conf:
                fail("conffiles line endings", "CRLF detected")
            raw_text = raw_conf.decode("utf-8", "replace")
            if not raw_text.endswith("\n") or raw_text.endswith("\n\n"):
                fail("conffiles termination", "must end with exactly one trailing newline")
            conffiles = [line.strip() for line in raw_text.splitlines() if line.strip()]
            bad = [p for p in conffiles if not p.startswith("/") or ".." in p.split("/")]
            if bad:
                fail("conffiles entry", f"not an absolute in-package path: {bad[:3]}")
            if len(conffiles) != len(set(conffiles)):
                fail("conffiles duplicate", str(conffiles))
            elif conffiles != sorted(conffiles):
                warn("conffiles order", "entries are not sorted")
            missing_cf = [p for p in CONFFILE_PATHS if p not in conffiles]
            (fail if missing_cf else ok)(
                "conffiles declare the service config",
                ("%s are conffiles" % ", ".join(CONFFILE_PATHS)) if not missing_cf
                else "%s missing from %s" % (missing_cf, conffiles))
        return {"fields": fields, "md5sums": md5_map, "names": names,
                "conffiles": conffiles}


def check_data(members: dict[str, bytes], control_info: dict) -> None:
    if "data.tar.xz" not in members:
        fail("data.tar.xz", "missing")
        return
    md5_map = control_info.get("md5sums", {})
    with read_tar_xz(members["data.tar.xz"], "data") as tf:
        regulars = {}
        dirs = set()
        symlinks = {}
        modes = set()
        problems = []
        for m in tf.getmembers():
            name = m.name
            # dpkg-deb 会额外写一个 "." 作为归档根条目（自写 ar+tar 版本没有），
            # 归一成 "./" 再判断，避免把权威实现产出的合法包判成不合规。
            if name == ".":
                name = "./"
            if not name.startswith("./"):
                problems.append((name, "path does not start with ./"))
                continue
            rel = name[2:]
            if name.startswith("./.") or ".." in rel.split("/"):
                problems.append((name, "unexpected dot segment"))
            if m.uid != 0 or m.gid != 0:
                problems.append((name, f"not root-owned ({m.uid}:{m.gid})"))
            if m.type == tarfile.DIRTYPE:
                dirs.add(rel)
            elif m.type == tarfile.SYMTYPE:
                symlinks[rel] = m.linkname
                if m.linkname.startswith("/") or ".." in m.linkname.split("/"):
                    problems.append((name, f"symlink target escapes the package: {m.linkname}"))
            elif m.type == tarfile.REGTYPE:
                regulars[rel] = m
                modes.add(m.mode & 0o777)
                if m.mode & 0o7000:
                    problems.append((name, f"setuid/setgid/sticky bit set: {oct(m.mode)}"))
                if m.mode & 0o022:
                    problems.append((name, f"group/other writable: {oct(m.mode)}"))
                if not (m.mode & 0o444) == 0o444:
                    problems.append((name, f"not world readable: {oct(m.mode)}"))
                top = rel.split("/")[0]
                if top not in {"usr", "etc"}:
                    problems.append((name, f"file outside /usr and /etc: /{top}"))
                computed = hashlib.md5(tf.extractfile(m).read()).hexdigest()
                expected = md5_map.get(rel)
                if expected is None:
                    problems.append((name, "not listed in md5sums"))
                elif expected != computed:
                    problems.append((name, "md5 mismatch"))
            else:
                problems.append((name, f"unexpected tar member type {m.type!r}"))

        for name, issue in problems:
            fail("data payload", f"{name}: {issue}")
        if not problems:
            ok("data payload integrity", f"{len(regulars)} files, all owned by root, listed and md5-verified")

        missing_dirs = []
        for rel in list(regulars) + list(symlinks):
            parts = rel.split("/")
            for i in range(1, len(parts)):
                parent = "/".join(parts[:i])
                if parent not in dirs:
                    missing_dirs.append(parent)
        missing_dirs = sorted(set(missing_dirs))
        if missing_dirs:
            fail("data directories", f"{len(missing_dirs)} parent directories absent from the tar")
        else:
            ok("data directories", f"{len(dirs)} directory entries cover every file")

        extra = set(md5_map) - set(regulars)
        if extra:
            fail("md5sums", f"{len(extra)} entries without a matching file: {sorted(extra)[:3]}")
        else:
            ok("md5sums", "matches the file set exactly")

        by_top: dict[str, int] = {}
        for rel, m in regulars.items():
            key = "/".join(rel.split("/")[:3]) if rel.startswith("usr/share") else "/".join(rel.split("/")[:2])
            by_top[key] = by_top.get(key, 0) + m.size
        record("INFO", "installed footprint", "")
        for key, size in sorted(by_top.items(), key=lambda kv: -kv[1])[:12]:
            record("INFO", f"  /{key}", f"{size/1048576:8.2f} MB")

        # ---- package specific expectations ---------------------------------
        expected = [
            f"usr/lib/{ARCH_TRIPLET['arm64'] if 'arm64' in control_info['fields'].get('Architecture','') else ''}/librkllmrt.so",
        ]
        arch = control_info["fields"].get("Architecture", "")
        triplet = "aarch64-linux-gnu" if arch == "arm64" else "arm-linux-gnueabihf"
        for path, why in (
            (f"usr/lib/{triplet}/librkllmrt.so", "runtime library in the multiarch path"),
            ("usr/include/rkllm/rkllm.h", "public header"),
            (f"usr/lib/{triplet}/pkgconfig/rkllm.pc", "pkg-config metadata"),
            (f"usr/lib/{triplet}/cmake/rkllm/rkllm-config.cmake", "CMake package"),
            ("usr/share/doc/" + control_info["fields"].get("Package", "") + "/copyright", "Debian copyright"),
            ("usr/share/doc/" + control_info["fields"].get("Package", "") + "/changelog.Debian.gz", "Debian changelog"),
        ):
            if path in regulars:
                ok("expected file", path)
            else:
                fail("expected file", f"{path} missing ({why})")

        # --- 视觉编码器 libimgenc.so（A2/hermetic 检查）-----------------------
        check_imgenc(regulars, tf, control_info["fields"].get("Package", "rkllm-runtime"))

        # --- /usr/bin/rkllm: the user facing front end -----------------------
        cli_rel = "usr/bin/rkllm"
        if cli_rel not in regulars:
            fail("cli installed", "/usr/bin/rkllm missing")
        else:
            member = regulars[cli_rel]
            body = tf.extractfile(member).read().decode("utf-8", "replace")
            if member.mode & 0o777 != 0o755:
                fail("cli mode", f"{oct(member.mode & 0o777)} != 0755")
            else:
                ok("cli mode", "0755")
            first = body.splitlines()[0] if body.splitlines() else ""
            if first != "#!/usr/bin/python3":
                fail("cli shebang", repr(first) or "missing")
            else:
                ok("cli shebang", first)
            # Unsubstituted template tokens would reach the board verbatim.
            leftovers = sorted(set(re.findall(r"@[A-Z][A-Z0-9_]*@", body)))
            if leftovers:
                fail("cli rendered", f"unsubstituted placeholders: {leftovers[:5]}")
            else:
                ok("cli rendered", "no @TOKEN@ left in the script")
            try:
                ast.parse(body)
                ok("cli syntax", "parses as Python 3")
            except SyntaxError as exc:
                fail("cli syntax", f"line {exc.lineno}: {exc.msg}")
            # standard library only: the package must not need pip on the board
            third_party = [mod for mod in ("flask", "gradio", "requests", "numpy", "torch")
                           if re.search(r"^\s*(?:import|from)\s+%s\b" % mod, body, re.M)]
            if third_party:
                fail("cli dependencies", f"imports third-party modules: {third_party}")
            else:
                ok("cli dependencies", "standard library only, nothing to pip install")
            # declared dependency for the interpreter that will run it
            if "python3" not in control_info["fields"].get("Depends", ""):
                fail("cli interpreter dependency", "Depends lacks python3")
            else:
                ok("cli interpreter dependency", "python3 declared in Depends")
            # helpers it calls by absolute path must really be in the package
            called = sorted(set(re.findall(r"/usr/bin/rkllm-[a-z0-9-]+", body)))
            missing = [p for p in called if p.lstrip("/") not in regulars]
            if missing:
                fail("cli helper paths", f"references helpers that are not shipped: {missing}")
            else:
                ok("cli helper paths", f"{len(called)} helper path(s) all shipped")

        # --- systemd unit ----------------------------------------------------
        unit_rel = "usr/lib/systemd/system/rkllm-server.service"
        if unit_rel not in regulars:
            fail("systemd unit", "rkllm-server.service missing")
        else:
            unit = tf.extractfile(regulars[unit_rel]).read().decode("utf-8", "replace")
            ok("systemd unit", "shipped under /usr/lib/systemd/system")
            for label, condition in (
                    ("ExecStart points at rkllm", "/usr/bin/rkllm serve" in unit),
                    ("EnvironmentFile", SERVER_DEFAULTS in unit),
                    ("[Install] section", "[Install]" in unit),
                    ("restart is rate limited", "StartLimitBurst=" in unit),
                    # Guarding on /dev/rknpu looks sensible but is wrong: 0.9.x
                    # drivers register the NPU as a DRM render node and never
                    # create that path, so the unit gets skipped on working
                    # boards. Whether the NPU works is decided by rkllm_init().
                    ("no bogus NPU path guard",
                     "ConditionPathExists=/dev/rknpu" not in unit)):
                (ok if condition else fail)(f"unit {label}", "present" if condition else "missing")
            # the file the unit reads must be the file declared in conffiles,
            # otherwise upgrades silently replace the operator's settings
            env_file = re.search(r"^EnvironmentFile=-?(\S+)", unit, re.M)
            declared_conffiles = control_info.get("conffiles", [])
            if env_file is None:
                fail("unit EnvironmentFile target", "the unit reads no configuration file")
            elif env_file.group(1) != SERVER_DEFAULTS:
                fail("unit EnvironmentFile target",
                     f"reads {env_file.group(1)}, but the conffile is {SERVER_DEFAULTS}")
            elif SERVER_DEFAULTS not in declared_conffiles:
                fail("unit EnvironmentFile target",
                     f"{SERVER_DEFAULTS} is not declared in DEBIAN/conffiles")
            else:
                ok("unit EnvironmentFile target", f"{SERVER_DEFAULTS}, declared as a conffile")
            # Direct ${VAR} expansion in ExecStart is a trap: systemd turns an
            # unset variable into an EMPTY ARGUMENT, which argparse rejects as an
            # unrecognised positional. The unit then dies with exit code 2 and
            # `systemctl status` shows nothing but "status=2".
            exec_lines = [line for line in unit.splitlines() if line.startswith("ExecStart=")]
            wrapped = bool(exec_lines) and "sh -c" in exec_lines[0]
            (ok if wrapped else fail)(
                "unit ExecStart survives unset vars",
                "wrapped in /bin/sh, where an empty variable disappears"
                if wrapped else
                "bare ${VAR} expansion would pass empty arguments to rkllm (exit code 2)")
            # A literal $$ is required: systemd expands $VAR itself, so a single
            # $ would leave the shell with an empty argument list.
            if "$$RKLLM_MODEL" not in unit:
                fail("unit escaping", "ExecStartPre must escape $$ for the shell")
            else:
                ok("unit escaping", "$$ stops systemd from pre-expanding the variables")
            # shipped but never enabled: enabling is the operator's decision
            if "enable" in unit.lower():
                fail("unit not self-enabling", "unit text mentions enable")
            else:
                ok("unit not self-enabling", "installed but not enabled or started")

        # --- service configuration: a conffile, documented in both languages --
        defaults_rel = SERVER_DEFAULTS.lstrip("/")
        dropin_rel = SERVER_DROPIN.lstrip("/")
        example_rel = SERVER_EXAMPLE.lstrip("/")
        if defaults_rel not in regulars:
            fail("conffile shipped", f"{SERVER_DEFAULTS} missing from the payload")
        if dropin_rel not in regulars:
            fail("drop-in conffile shipped", f"{SERVER_DROPIN} missing from the payload")
        if example_rel not in regulars:
            fail("config example shipped", f"{SERVER_EXAMPLE} missing from the payload")
        if defaults_rel in regulars:
            body = tf.extractfile(regulars[defaults_rel]).read().decode("utf-8", "replace")
            dropin_body = (tf.extractfile(regulars[dropin_rel]).read().decode("utf-8", "replace")
                           if dropin_rel in regulars else "")
            example_body = (tf.extractfile(regulars[example_rel]).read().decode("utf-8", "replace")
                            if example_rel in regulars else "")
            combined = body + "\n" + dropin_body + "\n" + example_body
            issues = []
            if "RKLLM_MODEL=" not in combined:
                issues.append("RKLLM_MODEL is not settable")
            # A conffile whose text depends on the package version gets rewritten
            # by every upgrade, which discards the operator's edits and any
            # `chmod 600` applied because an API key lives in it.
            version = control_info["fields"].get("Version", "")
            if version and version in body:
                issues.append(f"embeds the package version {version!r}: every revision "
                              "bump would rewrite the file")
            leftovers = sorted(set(re.findall(r"@[A-Z][A-Z0-9_]*@", body)))
            if leftovers:
                issues.append(f"unsubstituted placeholders: {leftovers[:3]}")
            # systemd reads this file (EnvironmentFile=), not a shell
            for line in body.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", stripped):
                    issues.append(f"line systemd cannot parse: {stripped[:40]!r}")
                elif "$(" in stripped or "`" in stripped:
                    issues.append(f"shell syntax in a value: {stripped[:40]!r}")
            # every parameter the service accepts has to be documented here, with
            # a commented example - that is the whole point of the file.
            # 2026-10-27 audit P1-3/P2-7: the old check only scraped 5 variable
            # names out of the unit text (`option_default(` no longer exists in
            # the CLI), so dead conffile keys were invisible while the report
            # still claimed "all parameters documented". Now read the packaged
            # rkllm/config.py + cli sources from the deb and cross-check every
            # documented RKLLM_* against a real read site, and vice versa.
            unit_text = tf.extractfile(regulars[unit_rel]).read().decode("utf-8", "replace") \
                if unit_rel in regulars else ""
            config_src_rel = "usr/lib/rkllm/current/rkllm/config.py"
            config_text = (tf.extractfile(regulars[config_src_rel])
                           .read().decode("utf-8", "replace")
                           if config_src_rel in regulars else "")
            cli_texts = []
            for rel_name, member in regulars.items():
                if (rel_name.startswith("usr/lib/rkllm/current/rkllm/")
                        and rel_name.endswith(".py")
                        and rel_name != config_src_rel):
                    cli_texts.append(
                        tf.extractfile(member).read().decode("utf-8", "replace"))
            coverage = conffile_env_coverage(combined, unit_text, config_text, cli_texts)
            wanted = coverage["forward"]
            if not config_text:
                issues.append("packaged rkllm/config.py missing: per-key conffile "
                              "check impossible")
            if coverage["dead"]:
                issues.append("conffile documents variable(s) the code never reads "
                              "(dead keys): %s" % coverage["dead"][:8])
            if coverage["forward_missing"]:
                issues.append("undocumented parameter(s): %s"
                              % coverage["forward_missing"][:8])
            if coverage["bad_targets"]:
                issues.append("LEGACY_ENV_MAP target(s) not in SCHEMA: %s"
                              % coverage["bad_targets"][:5])
            if coverage["uncovered"]:
                issues.append("no commented example (optional form) for: %s"
                              % coverage["uncovered"][:8])
            # 双语说明现由 rkllm-server-example 承载（conffile 已按要求去注释）
            cjk = [line for line in example_body.splitlines()
                   if re.search(r"[\u4e00-\u9fff]", line)]
            if len(cjk) < 10 or not re.search(r"English|\bEN\b", example_body):
                issues.append(f"example not bilingual: {len(cjk)} Chinese line(s)")
            if issues:
                fail("conffile content", "; ".join(issues[:4]))
            else:
                ok("conffile content", "%d lines, bilingual, version-independent, "
                                       "%d documented / %d consumed RKLLM_* variables "
                                       "cross-checked key by key"
                   % (len(body.splitlines()), len(coverage["documented"]),
                      len(coverage["consumed"])))

        # --- manual pages ----------------------------------------------------
        for rel, label, need_cjk in (
                ("usr/share/man/man1/rkllm.1.gz", "man page: English", False),
                ("usr/share/man/zh_CN/man1/rkllm.1.gz", "man page: zh_CN", True)):
            if rel not in regulars:
                fail(label, "missing")
                continue
            try:
                page = gzip.decompress(tf.extractfile(regulars[rel]).read()).decode("utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                fail(label, f"not a readable gzip/UTF-8 man page: {exc}")
                continue
            issues = []
            if not re.search(r"^\.TH\s+RKLLM\s+1\b", page, re.M):
                issues.append("missing `.TH RKLLM 1` header")
            leftovers = sorted(set(re.findall(r"@[A-Z][A-Z0-9_]*@", page)))
            if leftovers:
                issues.append(f"unsubstituted placeholders: {leftovers[:3]}")
            cjk = re.search(r"[\u4e00-\u9fff]", page)
            if need_cjk and not cjk:
                issues.append("no Chinese text - is this a copy of the English page?")
            if not need_cjk and cjk:
                issues.append("English page contains CJK text")
            # a man page must not carry raw source markup that man would print
            if "<html" in page.lower() or "&nbsp;" in page:
                issues.append("contains markup that would be shown verbatim")
            if issues:
                fail(label, "; ".join(issues))
            else:
                ok(label, "%d bytes, %d sections, %d options documented"
                   % (len(page), page.count("\n.SH "), page.count("\n.BI ")))

        # examples must not reference the upstream SDK relative layout
        offenders = []
        for rel in regulars:
            if "/share/" in rel and rel.endswith((".txt", ".sh", ".py", ".cmake")):
                body = tf.extractfile(regulars[rel]).read().decode("utf-8", "replace")
                # ignore comments: they legitimately describe the upstream layout
                code = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("#"))
                if "../../../rkllm-runtime" in code or "~/opts/gcc-arm" in code:
                    offenders.append(rel)
        if offenders:
            fail("examples relocated", f"{len(offenders)} example files still point at the SDK tree: {offenders[:3]}")
        else:
            ok("examples relocated", "no upstream relative path left in build scripts")

        kept_proxies = [r for r in regulars if "/rknn_server/" in r]
        if kept_proxies:
            fail("examples relocated", f"RKNN proxy server binaries still shipped: {kept_proxies[:2]}")
        else:
            ok("examples relocated", "RKNN proxy server (not an RKLLM component) excluded")

        # install() rules must stay inside the build tree, otherwise `make install`
        # writes files dpkg does not own and cannot remove -> violates the
        # "no residue after removal" requirement.
        escaped = []
        for rel in regulars:
            if rel.endswith("CMakeLists.txt"):
                body = tf.extractfile(regulars[rel]).read().decode("utf-8", "replace")
                code = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("#"))
                for m in re.finditer(r"install\s*\(([^)]*)\)", code, re.S):
                    dest = re.search(r"DESTINATION\s+(\S+)", m.group(1))
                    if dest and dest.group(1).startswith(("/", "${CMAKE_INSTALL_PREFIX}", "$ENV{")):
                        escaped.append(f"{rel}: DESTINATION {dest.group(1)}")
        if escaped:
            fail("install() sandboxed", f"{len(escaped)} absolute DESTINATION(s) could escape dpkg: {escaped[:3]}")
        else:
            ok("install() sandboxed", "every install(DESTINATION) is relative to the build-tree prefix")

        # no compiled junk / VCS data
        junk = [r for r in regulars if re.search(r"(\.o|\.a|\.gitignore)$", r) and "/share/" not in r and "opencv" not in r]
        if junk:
            warn("data payload content", f"{len(junk)} suspicious objects outside examples: {junk[:3]}")
        else:
            ok("data payload content", "no stray build artefacts outside examples")

        # --- version single-source consistency -------------------------------
        # control / changelog / packaged DEFAULT_VERSION must agree; otherwise a
        # revision bump leaves a package that reports a different version at
        # runtime than dpkg thinks it installed. The changelog is checked in
        # full: dpkg would accept a duplicated or non-monotonic history, but the
        # packaged file is what a reviewer reads, so every entry must be a real
        # Debian stanza with its own maintainer/date trailer.
        package = control_info["fields"].get("Package", "")
        control_version = control_info["fields"].get("Version", "")
        changelog_rel = "usr/share/doc/%s/changelog.Debian.gz" % package
        if changelog_rel in regulars:
            try:
                changelog_text = gzip.decompress(
                    tf.extractfile(regulars[changelog_rel]).read()
                ).decode("utf-8", "replace")
            except (OSError, EOFError) as exc:
                fail("changelog readable", str(exc))
            else:
                entries, problems = parse_changelog(changelog_text)
                problems += validate_changelog(
                    entries, expected_package=package,
                    expected_version=control_version)
                leftover = sorted(set(
                    re.findall(r"@[A-Z][A-Z0-9_]*@", changelog_text)))
                if leftover:
                    problems.append(
                        "unsubstituted placeholder(s) in the packaged changelog: "
                        "%s" % leftover[:5])
                if problems:
                    for problem in problems[:6]:
                        fail("changelog structure", problem)
                    if len(problems) > 6:
                        fail("changelog structure",
                             "%d more problem(s); see release_check.py for the "
                             "full list" % (len(problems) - 6))
                else:
                    ok("changelog structure",
                       "%d entries %s .. %s, versions strictly decreasing, "
                       "every entry has a maintainer/date trailer"
                       % (len(entries), entries[0].version, entries[-1].version))
        else:
            fail("changelog present", changelog_rel)

        init_rel = "usr/lib/rkllm/current/rkllm/__init__.py"
        if init_rel in regulars:
            body = tf.extractfile(regulars[init_rel]).read().decode("utf-8", "replace")
            m = re.search(r'^DEFAULT_VERSION\s*=\s*"([^"]+)"', body, re.M)
            if not m:
                fail("packaged DEFAULT_VERSION", "not found in rkllm/__init__.py")
            elif m.group(1) != control_version:
                fail("packaged DEFAULT_VERSION",
                     f"{m.group(1)} != control {control_version}")
            else:
                ok("packaged DEFAULT_VERSION", m.group(1))
        else:
            fail("packaged rkllm/__init__.py", init_rel + " missing")

        mtimes = {m.mtime for m in tf.getmembers()}
        if len(mtimes) == 1:
            ok("reproducible timestamps", f"all members share mtime {mtimes.pop()}")
        else:
            warn("reproducible timestamps", f"{len(mtimes)} distinct mtimes")


def simulate_removal(members: dict[str, bytes]) -> None:
    """Everything dpkg deletes must be either a file or a directory this package created."""
    with read_tar_xz(members["data.tar.xz"], "data") as tf:
        owned_dirs = {m.name[2:].rstrip("/") for m in tf.getmembers() if m.type == tarfile.DIRTYPE}
        owned_files = {m.name[2:] for m in tf.getmembers() if m.type != tarfile.DIRTYPE}
    system_dirs = {"usr", "usr/bin", "usr/share", "usr/share/doc", "usr/include", "usr/lib",
                   "etc", "etc/default", "usr/lib/" + ("aarch64-linux-gnu"),
                   "usr/share/man", "etc/ld.so.conf.d"}
    leftover = sorted(d for d in owned_dirs if d in system_dirs)
    record("INFO", "removal: shared system dirs touched", ", ".join("/" + d for d in leftover) or "none")
    private = sorted("/" + d for d in owned_dirs if d not in system_dirs)
    if private:
        record("INFO", "removal: package-private dirs removed with the package",
               ", ".join(private))
    record("INFO", "removal: files tracked by dpkg", f"{len(owned_files)} entries, " +
           "nothing is ever written outside this list, except the sanctioned "
           "system-pip sherpa-onnx install (postinst) which postrm uninstalls and "
           "cleans up; postinst/postrm also run ldconfig and unlink the service "
           "conffiles (main + .d) on remove as well as purge")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("deb", nargs="?", default=None,
                    help="package to check; defaults to the single .deb in dist/")
    args = ap.parse_args()
    if args.deb:
        deb = Path(args.deb)
    else:
        # Discover it rather than hardcoding a version, otherwise every revision
        # bump silently breaks the default invocation.
        candidates = sorted((ROOT / "dist").glob("*.deb"))
        if not candidates:
            print("no .deb in dist/ - build one first")
            return 2
        if len(candidates) > 1:
            print("several packages in dist/, pick one explicitly:")
            for candidate in candidates:
                print("  %s" % candidate)
            return 2
        deb = candidates[0]
    if not deb.exists():
        print(f"deb not found: {deb}")
        return 2
    members = check_container(deb)
    control_info = check_control(members)
    if control_info:
        check_data(members, control_info)
        simulate_removal(members)

    width = max(len(c) for _, c, _ in results)
    failures = warnings = 0
    for level, check, message in results:
        if level == "FAIL":
            failures += 1
        if level == "WARN":
            warnings += 1
        line = f"[{level:4s}] {check:<{width}}  {message}" if message else f"[{level:4s}] {check}"
        print(line)
    print("-" * 72)
    print(f"deb      : {deb}  ({deb.stat().st_size/1048576:.2f} MB)")
    print(f"checks   : {len(results)}   FAIL={failures}   WARN={warnings}")
    return 1 if failures else 0


ARCH_TRIPLET = {"arm64": "aarch64-linux-gnu", "armhf": "arm-linux-gnueabihf"}

if __name__ == "__main__":
    sys.exit(main())
