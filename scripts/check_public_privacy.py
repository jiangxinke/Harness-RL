"""Stdlib prepublication check; diagnostics never include matched content.

External denylist JSON has the form {"terms": ["literal value", ...]}.
The check covers current tracked files by default or changed index files with
--staged, plus an optional commit message. It is not a complete privacy audit.
Only tests/fixtures lines explicitly marked ``public-privacy: synthetic`` may
omit the absolute-home-path rule; credentials and exact deny terms still apply.
External per-line reviews allow path/IP and assignment-candidate findings only.
Gitlinks/submodule contents require separate manual coverage. Binary files are
scanned for obvious byte patterns, without decoding compressed formats.
"""

import argparse
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import stat
import subprocess

HOME_PATH = re.compile(r"(?:/(?:home|Users)/|[A-Za-z]:\\Users\\)([\w.-]+)")
PLACEHOLDER_USERS = {"user", "username", "your-user", "your_user", "your-username", "your_username",
                     "example-user", "example_user", "runner"}
IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
IPV6 = re.compile(r"(?<![\w:])(?:[\da-fA-F]{0,4}:){2,}[\da-fA-F:.]*(?![\w:])")
DOCUMENTATION_NETS = tuple(ipaddress.ip_network(value) for value in (
    "192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24", "2001:db8::/32"))
TOKEN = re.compile(r"\b(?:sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|"
                   r"github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{16,}|"
                   r"(?:AKIA|ASIA)[A-Z0-9]{16})\b")
BEARER = re.compile(r"\bBearer\s+([A-Za-z0-9_./+=-]{8,})", re.I)
ASSIGNMENT = re.compile(r"\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key|client[_-]?secret|"
                        r"password)\b[\"']?\s*[:=]\s*[\"']([A-Za-z0-9_./+=-]{8,})[\"']", re.I)
PRIVATE_KEY = re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----")
URL_USERINFO = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://([^\s/:@]+):([^\s/@]+)@")
ARTIFACT_SUFFIXES = {".log", ".pid", ".pt", ".pth", ".ckpt", ".distcp", ".safetensors", ".sqlite", ".sqlite3"}
ARTIFACT_ROOTS = {"data", "outputs", "artifacts", "checkpoints", "logs", "metrics", "results", "runs",
                  "tensorboard", "wandb"}
ARTIFACT_PARTS = {".deer-flow", ".ray", "ray_results", "__pycache__", ".pytest_cache", ".ruff_cache"}


class CheckError(Exception):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise CheckError("configuration-error")


def git(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, check=False)
    if result.returncode:
        raise CheckError("scan-error")
    return result.stdout


def placeholder(value):
    return bool(re.fullmatch(r"(?:example|synthetic|fixture|placeholder|dummy|test|your)(?:[_-][A-Za-z0-9]+)*|"
                             r"replace[_-]me|changeme|none|null|undefined|empty|not[_-]applicable|n/a", value, re.I))


def matches(text, terms, synthetic=False):
    found = []
    if not synthetic:
        for match in HOME_PATH.finditer(text):
            if match[1].lower() not in PLACEHOLDER_USERS:
                found.append((*match.span(), "absolute-user-path"))
    for pattern in (IPV4, IPV6):
        for match in pattern.finditer(text):
            try:
                address = ipaddress.ip_address(match[0])
            except ValueError:
                continue
            if address.is_loopback or address.is_unspecified or any(
                address.version == network.version and address in network for network in DOCUMENTATION_NETS
            ):
                continue
            found.append((*match.span(), "real-ip-address"))
    found.extend((*match.span(), "credential-token") for match in TOKEN.finditer(text))
    for pattern in (ASSIGNMENT, BEARER):
        for match in pattern.finditer(text):
            if not placeholder(match[1]):
                found.append((*match.span(), "credential-assignment-candidate"))
    found.extend((*match.span(), "private-key") for match in PRIVATE_KEY.finditer(text))
    for match in URL_USERINFO.finditer(text):
        if (not any(symbol in match[1] + match[2] for symbol in ("$", "{", "}", "<", ">"))
                and match[2].lower() not in {"pass", "password", "passwd"} and not placeholder(match[2])):
            found.append((*match.span(), "credential-assignment-candidate"))
    for value in terms:
        start = 0
        while (start := text.find(value, start)) >= 0:
            found.append((start, start + len(value), "denylist-value"))
            start += len(value)
    return found


def safe_label(name, terms):
    ranges = []
    for start, end, _ in sorted(matches(name, terms)):
        if ranges and start <= ranges[-1][1]:
            ranges[-1][1] = max(end, ranges[-1][1])
        else:
            ranges.append([start, end])
    value = name
    for start, end in reversed(ranges):
        value = value[:start] + "[redacted]" + value[end:]
    return value.encode("unicode_escape").decode("ascii")


def artifact(name):
    parts = Path(name).parts
    leaf = Path(name).name.lower()
    return bool(parts and (parts[0] in ARTIFACT_ROOTS or ARTIFACT_PARTS.intersection(parts)
                          or Path(name).suffix.lower() in ARTIFACT_SUFFIXES
                          or (leaf.startswith(".env.") and leaf not in {".env.example", ".env.sample", ".env.template"})
                          or leaf.startswith("events.out.tfevents.") or leaf in {
                              ".env", ".env.local", "credentials.json", "ray-auth-token", "launcher.exit",
                              "driver.exit", "replication-receipt.json", "resolved_config.yaml",
                              "environment.json", "command.txt", "completion_audit.json"}))


def inspect_lines(name, lines, terms, findings, reviews, used_reviews):
    fixture = bool({"test", "tests", "fixtures"}.intersection(Path(name).parts))
    for number, raw in enumerate(lines, 1):
        text = raw.decode("utf-8", errors="replace")
        synthetic = fixture and "public-privacy: synthetic" in text
        present = matches(text, terms, synthetic=synthetic)
        approved = set()
        for category in ("absolute-user-path", "real-ip-address", "credential-assignment-candidate"):
            key = (name, number, category)
            digest = reviews.get(key)
            if digest is None:
                continue
            line_bytes = raw.removesuffix(b"\n").removesuffix(b"\r")
            if hashlib.sha256(line_bytes).hexdigest() != digest or key[2] not in {item[2] for item in present}:
                raise CheckError("review-error")
            approved.add(key[2])
            used_reviews.add(key)
        for _, _, category in present:
            if category in approved:
                continue
            findings.add((name, number, category))


def read_terms(path, root):
    if path is None:
        return []
    try:
        if path.resolve().is_relative_to(root) or path.stat().st_size > 1024 * 1024:
            raise CheckError("configuration-error")
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise CheckError("configuration-error") from None
    if not isinstance(value, dict) or set(value) != {"terms"} or not isinstance(value["terms"], list):
        raise CheckError("configuration-error")
    terms = value["terms"]
    if not terms or any(not isinstance(term, str) or not term or "\n" in term or "\r" in term for term in terms):
        raise CheckError("configuration-error")
    return list(dict.fromkeys(terms))


def read_reviews(path, root):
    if path is None:
        return {}
    try:
        if path.resolve().is_relative_to(root) or path.stat().st_size > 1024 * 1024:
            raise CheckError("configuration-error")
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise CheckError("configuration-error") from None
    if not isinstance(value, dict) or set(value) != {"reviews"} or not isinstance(value["reviews"], list):
        raise CheckError("configuration-error")
    reviews = {}
    for item in value["reviews"]:
        if not isinstance(item, dict) or set(item) != {"path", "line", "category", "line_sha256"}:
            raise CheckError("configuration-error")
        name, line, category, digest = (item[key] for key in ("path", "line", "category", "line_sha256"))
        if (not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts
                or Path(name).as_posix() != name or type(line) is not int or line < 1
                or not isinstance(category, str) or category not in {
                    "absolute-user-path", "real-ip-address", "credential-assignment-candidate"}
                or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
            raise CheckError("configuration-error")
        key = (name, line, category)
        if key in reviews:
            raise CheckError("configuration-error")
        reviews[key] = digest
    return reviews


def scan(root, staged, terms, reviews, used_reviews):
    tracked = {}
    for record in git(root, "ls-files", "--stage", "-z").split(b"\0"):
        if not record:
            continue
        header, name = record.split(b"\t", 1)
        mode, _, stage = header.split()
        if stage != b"0":
            raise CheckError("scan-error")
        tracked[os.fsdecode(name)] = mode
    names = list(tracked)
    if staged:
        names = [os.fsdecode(name) for name in git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR",
                                                  "-z").split(b"\0") if name]
    findings = set()
    for name in names:
        if not staged and not os.path.lexists(root / name):
            continue
        for _, _, category in matches(name, terms):
            findings.add((name, 1, category))
        if artifact(name):
            findings.add((name, 1, "private-runtime-artifact"))
            continue
        if tracked.get(name) == b"160000":
            continue
        if staged:
            inspect_lines(name, git(root, "show", ":" + name).splitlines(keepends=True), terms, findings,
                          reviews, used_reviews)
        else:
            path = root / name
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(info.st_mode):
                inspect_lines(name, [os.fsencode(os.readlink(path))], terms, findings, reviews, used_reviews)
            elif stat.S_ISREG(info.st_mode):
                with path.open("rb") as stream:
                    inspect_lines(name, stream, terms, findings, reviews, used_reviews)
            else:
                raise CheckError("scan-error")
    return findings


def main(argv=None):
    parser = Parser(prog="check_public_privacy", description=__doc__, allow_abbrev=False)
    parser.add_argument("--staged", action="store_true", help="Scan changed Git index content instead of tracked worktree")
    parser.add_argument("--commit-message-file", type=Path, help="Additionally inspect a commit message; its path is not printed")
    parser.add_argument("--denylist-file", type=Path, help='External JSON object with a nonempty "terms" list of exact literals')
    parser.add_argument("--review-file", type=Path, help='External "reviews" list: path, line, category, line_sha256; '
                        'only path/IP/assignment-candidate findings; selected line SHA256 removes CR/LF')
    try:
        options = parser.parse_args(argv)
        root = Path(os.fsdecode(git(Path.cwd(), "rev-parse", "--show-toplevel")).strip()).resolve()
        terms = read_terms(options.denylist_file, root)
        reviews = read_reviews(options.review_file, root)
        used_reviews = set()
        findings = scan(root, options.staged, terms, reviews, used_reviews)
        if options.commit_message_file:
            with options.commit_message_file.open("rb") as stream:
                inspect_lines("<commit-message>", stream, terms, findings, reviews, used_reviews)
        if used_reviews != set(reviews):
            raise CheckError("review-error")
        for name, number, category in sorted(findings):
            print(f"{safe_label(name, terms)}:{number}:{category}")
        return int(bool(findings))
    except CheckError as error:
        print(f"<checker>:0:{error.args[0]}")
        return 2
    except (OSError, ValueError):
        print("<checker>:0:scan-error")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
