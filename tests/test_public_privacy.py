"""Public checks use synthetic secrets and local Git repositories only."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_public_privacy.py"


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    value = tmp_path / "repository"
    value.mkdir()
    git(value, "init", "-q")
    git(value, "config", "user.name", "Synthetic Author")
    git(value, "config", "user.email", "author@example.invalid")
    return value


def track(repo, name, text):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    git(repo, "add", "--", name)
    return path


def run(repo, *args):
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-I", "-S", str(SCRIPT), *map(str, args)], cwd=repo,
                          env=environment, capture_output=True, text=True, timeout=20)


def synthetic_path():
    return "/" + "/".join(("home", "FictionalOwner", "private", "experiment"))


def assert_private(result, values):
    for value in values:
        assert value not in result.stdout
        assert value not in result.stderr
    assert result.stderr == ""


def test_default_scans_tracked_worktree_and_never_prints_hit(repo):
    private = synthetic_path()
    track(repo, "guide.txt", "safe first line\n" + private + "\n")
    (repo / "untracked.txt").write_text(private)
    result = run(repo)
    assert result.returncode == 1
    assert result.stdout == "guide.txt:2:absolute-user-path\n"
    assert_private(result, (private, "FictionalOwner", "untracked.txt"))


def test_checker_and_synthetic_tests_pass_their_own_default_scan(repo):
    track(repo, "scripts/check_public_privacy.py", SCRIPT.read_text())
    track(repo, "tests/test_public_privacy.py", Path(__file__).read_text())
    result = run(repo)
    assert result.returncode == 0 and result.stdout == result.stderr == ""


def test_staged_reads_index_not_worktree(repo):
    path = track(repo, "guide.txt", "safe\n")
    git(repo, "commit", "-qm", "Initial synthetic change")
    path.write_text(synthetic_path() + "\n")
    git(repo, "add", "guide.txt")
    path.write_text("safe again\n")
    result = run(repo, "--staged")
    assert result.returncode == 1
    assert result.stdout == "guide.txt:1:absolute-user-path\n"
    assert_private(result, (synthetic_path(),))
    assert run(repo).returncode == 0


def test_staged_does_not_scan_unstaged_or_unchanged_private_content(repo):
    path = track(repo, "guide.txt", synthetic_path() + "\n")
    git(repo, "commit", "-qm", "Initial synthetic change")
    path.write_text(synthetic_path() + " edited\n")
    track(repo, "clean.txt", "safe\n")
    result = run(repo, "--staged")
    assert result.returncode == 0 and result.stdout == result.stderr == ""


def test_staged_deleted_files_are_not_published(repo):
    track(repo, "old.txt", synthetic_path())
    git(repo, "commit", "-qm", "Initial synthetic change")
    git(repo, "rm", "old.txt")
    assert run(repo, "--staged").returncode == 0


def test_commit_message_is_checked_without_exposing_message_or_path(repo, tmp_path):
    private = ".".join(("10", "77", "88", "99"))
    message = tmp_path / "private-message.txt"
    message.write_text("Title\n\nEndpoint " + private + "\n")
    result = run(repo, "--staged", "--commit-message-file", message)
    assert result.returncode == 1
    assert result.stdout == "<commit-message>:3:real-ip-address\n"
    assert_private(result, (private, str(message)))


@pytest.mark.parametrize("value,category", [
    ("/" + "/".join(("Users", "FictionalOwner", "project")), "absolute-user-path"),
    ("C:" + "\\".join(("", "Users", "FictionalOwner", "project")), "absolute-user-path"),
    (".".join(("10", "77", "88", "99")), "real-ip-address"),
    (":".join(("fd77", "abcd", "1234", "0", "0", "0", "0", "1")), "real-ip-address"),
    ("sk-" + "S" * 30, "credential-token"),
    ("ghp_" + "Q" * 36, "credential-token"),
    ("hf_" + "R" * 30, "credential-token"),
    ("AKIA" + "Z" * 16, "credential-token"),
    ('api_key = "' + "Q" * 24 + '"', "credential-assignment-candidate"),
    ("Bearer " + "B" * 32, "credential-assignment-candidate"),
    ("-----BEGIN " + "OPENSSH PRIVATE KEY-----", "private-key"),
    ("-----BEGIN " + "PRIVATE KEY-----", "private-key"),
])
def test_obvious_private_content_is_rejected_and_redacted(repo, value, category):
    track(repo, "example.txt", "first\n" + value + "\n")
    result = run(repo)
    assert result.returncode == 1
    assert f"example.txt:2:{category}\n" in result.stdout
    assert_private(result, (value,))


@pytest.mark.parametrize("text", [
    "https://github.com/THUDM/slime/pull/2591\nhttps://arxiv.org/abs/2101.00001\n",
    "host=127.0.0.1 bind=0.0.0.0 ipv6=::1 any=::\n",
    "doc endpoints 192.0.2.1 198.51.100.2 203.0.113.3 2001:db8::1\n",
    "--actor-num-nodes ${NODES} --actor-num-gpus-per-node ${GPUS} --tensor-model-parallel-size 2\n",
    "/home/<user>/repo /home/${USER}/repo /home/USERNAME/repo /Users/your-user/repo\n",
    'api_key = "YOUR_API_KEY"\nauth_token = "${TOKEN}"\npassword = "<password>"\n',
])
def test_public_links_generic_networking_topology_and_placeholders_are_allowed(repo, text):
    track(repo, "guide.md", text)
    result = run(repo)
    assert result.returncode == 0 and result.stdout == result.stderr == ""


@pytest.mark.parametrize("name", ["runs/example.json", "driver.log", "checkpoint.pt", "launcher.pid",
                                      "events.out.tfevents.synthetic", ".deer-flow/session.json", ".env",
                                      "custom/.env.production", "custom/resolved_config.yaml",
                                      "custom/environment.json", "custom/command.txt", "custom/metrics/completion_audit.json"])
def test_private_runtime_artifact_names_are_rejected_without_reading_payload(repo, name):
    track(repo, name, "synthetic artifact\n")
    result = run(repo)
    assert result.returncode == 1
    assert f"{name}:1:private-runtime-artifact\n" in result.stdout


def test_external_literal_denylist_and_filename_hits_do_not_leak(repo, tmp_path):
    private = "FictionalHost77"
    name = f"notes/{private}.txt"
    track(repo, name, private + "\n")
    denylist = tmp_path / "denylist.json"
    denylist.write_text(json.dumps({"terms": [private]}))
    result = run(repo, "--denylist-file", denylist)
    assert result.returncode == 1
    assert "denylist-value" in result.stdout and "[redacted]" in result.stdout
    assert_private(result, (private, str(denylist)))


def test_denylist_values_are_literal_not_regex(repo, tmp_path):
    track(repo, "guide.txt", "patternXYZ\n")
    denylist = tmp_path / "denylist.json"
    denylist.write_text(json.dumps({"terms": ["pattern.*"]}))
    assert run(repo, "--denylist-file", denylist).returncode == 0
    track(repo, "guide.txt", "pattern.*\n")
    result = run(repo, "--denylist-file", denylist)
    assert result.returncode == 1
    assert_private(result, ("pattern.*",))


@pytest.mark.parametrize("content", ["not json", "{}", "[]", '{"terms": []}', '{"terms": [""]}',
                                     '{"terms": [42]}', '{"terms": ["value"], "other": true}'])
def test_invalid_denylist_fails_closed_without_echo(repo, tmp_path, content):
    path = tmp_path / "FictionalPrivateLocation.json"
    path.write_text(content)
    result = run(repo, "--denylist-file", path)
    assert result.returncode == 2 and result.stdout == "<checker>:0:configuration-error\n"
    assert_private(result, (str(path), content))


def test_denylist_inside_repository_is_rejected(repo):
    path = repo / "denylist.json"
    path.write_text(json.dumps({"terms": ["FictionalHost77"]}))
    result = run(repo, "--denylist-file", path)
    assert result.returncode == 2
    assert_private(result, (str(path), "FictionalHost77"))


def test_symlink_target_is_scanned_without_following_external_file(repo, tmp_path):
    target = tmp_path / "external.txt"
    target.write_text(synthetic_path())
    (repo / "link.txt").symlink_to(target)
    git(repo, "add", "link.txt")
    assert run(repo).returncode == 0
    (repo / "link.txt").unlink()
    (repo / "link.txt").symlink_to(synthetic_path())
    result = run(repo)
    assert result.returncode == 1
    assert_private(result, (synthetic_path(),))


def test_missing_input_and_non_repository_have_sanitized_exit2(repo, tmp_path):
    result = run(repo, "--commit-message-file", tmp_path / "FictionalMissing.txt")
    assert result.returncode == 2 and result.stdout == "<checker>:0:scan-error\n"
    assert_private(result, (str(tmp_path),))
    result = run(tmp_path)
    assert result.returncode == 2 and result.stdout == "<checker>:0:scan-error\n"
    assert result.stderr == ""


def test_synthetic_marker_is_narrow_line_only_and_fixture_only(repo):
    private = synthetic_path()
    track(repo, "tests/fixture.txt", private + " public-privacy: synthetic\n" + private + "\n")
    result = run(repo)
    assert result.returncode == 1
    assert result.stdout == "tests/fixture.txt:2:absolute-user-path\n"
    track(repo, "tests/fixture.txt", "safe\n")
    track(repo, "docs/guide.txt", private + " public-privacy: synthetic\n")
    result = run(repo)
    assert result.stdout == "docs/guide.txt:1:absolute-user-path\n"
    assert_private(result, (private,))


def test_synthetic_marker_never_bypasses_credentials_or_exact_terms(repo, tmp_path):
    secret = "sk-" + "T" * 30
    host = "FictionalHost77"
    track(repo, "tests/fixture.txt", synthetic_path() + " " + secret + " " + host
          + " public-privacy: synthetic\n")
    denylist = tmp_path / "denylist.json"
    denylist.write_text(json.dumps({"terms": [host]}))
    result = run(repo, "--denylist-file", denylist)
    assert result.returncode == 1
    assert result.stdout == "tests/fixture.txt:1:credential-token\ntests/fixture.txt:1:denylist-value\n"
    assert_private(result, (secret, host))


def test_overlapping_filename_matches_are_completely_redacted(repo, tmp_path):
    secret = "sk-" + "V" * 30
    track(repo, "notes/" + secret + ".txt", "safe\n")
    denylist = tmp_path / "denylist.json"
    denylist.write_text(json.dumps({"terms": [secret, secret[3:]]}))
    result = run(repo, "--denylist-file", denylist)
    assert result.returncode == 1
    assert result.stdout == "notes/[redacted].txt:1:credential-token\nnotes/[redacted].txt:1:denylist-value\n"
    assert_private(result, (secret, secret[3:]))


def test_staged_rename_and_symlink_use_actual_index_content(repo):
    track(repo, "before.txt", "safe\n")
    git(repo, "commit", "-qm", "Initial synthetic change")
    git(repo, "mv", "before.txt", "after.txt")
    (repo / "after.txt").write_text(synthetic_path() + "\n")
    git(repo, "add", "after.txt")
    result = run(repo, "--staged")
    assert result.returncode == 1 and result.stdout == "after.txt:1:absolute-user-path\n"
    (repo / "after.txt").write_text("safe\n")
    git(repo, "add", "after.txt")
    (repo / "linked.txt").symlink_to(synthetic_path())
    git(repo, "add", "linked.txt")
    result = run(repo, "--staged")
    assert result.returncode == 1 and result.stdout == "linked.txt:1:absolute-user-path\n"


def test_binary_ascii_secret_is_detected_without_echo(repo):
    private = synthetic_path()
    path = track(repo, "asset.bin", "placeholder")
    path.write_bytes(b"\x00\xff" + private.encode() + b"\x00")
    result = run(repo)
    assert result.returncode == 1 and result.stdout == "asset.bin:1:absolute-user-path\n"
    assert_private(result, (private,))


def review_file(tmp_path, name, line, text, category="absolute-user-path"):
    path = tmp_path / "review.json"
    path.write_text(json.dumps({"reviews": [{"path": name, "line": line, "category": category,
                                             "line_sha256": hashlib.sha256(text.encode()).hexdigest()}]}))
    return path


def test_external_review_is_exact_line_category_hash_and_does_not_echo(repo, tmp_path):
    private = synthetic_path()
    track(repo, "tests/fixture.txt", private + "\n" + private + "\n")
    reviewed = review_file(tmp_path, "tests/fixture.txt", 1, private)
    result = run(repo, "--review-file", reviewed)
    assert result.returncode == 1
    assert result.stdout == "tests/fixture.txt:2:absolute-user-path\n"
    assert_private(result, (private, str(reviewed)))
    track(repo, "tests/fixture.txt", private + "\n")
    result = run(repo, "--review-file", reviewed)
    assert result.returncode == 0 and result.stdout == result.stderr == ""


def test_review_hash_mismatch_fails_even_when_modified_content_is_clean(repo, tmp_path):
    private = synthetic_path()
    track(repo, "fixture.txt", private + " edited\n")
    reviewed = review_file(tmp_path, "fixture.txt", 1, private)
    result = run(repo, "--review-file", reviewed)
    assert result.returncode == 2 and result.stdout == "<checker>:0:review-error\n"
    assert_private(result, (private, str(reviewed)))
    track(repo, "fixture.txt", "safe\n")
    assert run(repo, "--review-file", reviewed).returncode == 2


def test_review_staged_hash_checks_index_bytes_and_accepts_crlf(repo, tmp_path):
    private = synthetic_path()
    path = track(repo, "fixture.txt", private + "\r\n")
    reviewed = review_file(tmp_path, "fixture.txt", 1, private)
    path.write_text("unstaged safe content\n")
    result = run(repo, "--staged", "--review-file", reviewed)
    assert result.returncode == 0 and result.stdout == result.stderr == ""


def test_review_ip_cannot_hide_other_categories_or_external_denylist(repo, tmp_path):
    private_ip = ".".join(("10", "77", "88", "99"))
    token = "sk-" + "P" * 30
    text = private_ip + " " + token
    track(repo, "fixture.txt", text)
    reviewed = review_file(tmp_path, "fixture.txt", 1, text, "real-ip-address")
    denylist = tmp_path / "denylist.json"
    denylist.write_text(json.dumps({"terms": [private_ip]}))
    result = run(repo, "--review-file", reviewed, "--denylist-file", denylist)
    assert result.returncode == 1
    assert result.stdout == "fixture.txt:1:credential-token\nfixture.txt:1:denylist-value\n"
    assert_private(result, (private_ip, token))


@pytest.mark.parametrize("category", ["credential-token", "private-key", "private-runtime-artifact", "denylist-value"])
def test_review_cannot_allow_credential_key_artifact_or_deny_categories(repo, tmp_path, category):
    reviewed = review_file(tmp_path, "fixture.txt", 1, "synthetic", category)
    result = run(repo, "--review-file", reviewed)
    assert result.returncode == 2 and result.stdout == "<checker>:0:configuration-error\n"
    assert_private(result, (str(reviewed),))


@pytest.mark.parametrize("name", ["../outside.txt", "/outside.txt", "fixture.txt"])
def test_review_path_or_missing_selected_line_fails_closed(repo, tmp_path, name):
    reviewed = review_file(tmp_path, name, 1, synthetic_path())
    result = run(repo, "--review-file", reviewed)
    assert result.returncode == 2
    assert result.stdout in {"<checker>:0:configuration-error\n", "<checker>:0:review-error\n"}
    assert_private(result, (synthetic_path(), str(reviewed)))


def test_review_inside_repository_is_rejected(repo):
    path = repo / "review.json"
    path.write_text(json.dumps({"reviews": []}))
    result = run(repo, "--review-file", path)
    assert result.returncode == 2 and result.stdout == "<checker>:0:configuration-error\n"
    assert_private(result, (str(path),))


def test_known_credential_pattern_cannot_claim_placeholder_or_synthetic(repo):
    token = "sk-" + "example_" + "Q" * 30
    track(repo, "tests/fixture.txt", token + " public-privacy: synthetic\n")
    result = run(repo)
    assert result.returncode == 1 and result.stdout == "tests/fixture.txt:1:credential-token\n"
    assert_private(result, (token,))


def test_invalid_review_category_type_has_only_sanitized_diagnostic(repo, tmp_path):
    path = tmp_path / "review.json"
    path.write_text(json.dumps({"reviews": [{"path": "fixture.txt", "line": 1,
                                             "category": [], "line_sha256": "0" * 64}]}))
    result = run(repo, "--review-file", path)
    assert result.returncode == 2 and result.stdout == "<checker>:0:configuration-error\n"
    assert result.stderr == ""


@pytest.mark.parametrize("password", ["Q9" + "R" * 20, "Q9"])
def test_url_userinfo_candidate_requires_exact_manual_review_without_echo(repo, tmp_path, password):
    private = "https://" + "FictionalOperator:" + password + "@example.invalid/resource"
    track(repo, "guide.txt", private)
    result = run(repo)
    assert result.returncode == 1 and result.stdout == "guide.txt:1:credential-assignment-candidate\n"
    assert_private(result, (private, "FictionalOperator"))
    reviewed = review_file(tmp_path, "guide.txt", 1, private, "credential-assignment-candidate")
    result = run(repo, "--review-file", reviewed)
    assert result.returncode == 0 and result.stdout == result.stderr == ""
    assert_private(result, (private, "FictionalOperator"))


@pytest.mark.parametrize("token", ["sk-" + "S" * 30, "ghp_" + "Q" * 36, "hf_" + "R" * 30])
def test_url_candidate_review_cannot_suppress_known_token_or_denylist(repo, tmp_path, token):
    private = "https://" + "FictionalOperator:" + token + "@example.invalid/resource"
    track(repo, "guide.txt", private)
    reviewed = review_file(tmp_path, "guide.txt", 1, private, "credential-assignment-candidate")
    result = run(repo, "--review-file", reviewed)
    assert result.returncode == 1 and result.stdout == "guide.txt:1:credential-token\n"
    assert_private(result, (private, token))
    denylist = tmp_path / "denylist.json"
    denylist.write_text(json.dumps({"terms": [token]}))
    result = run(repo, "--review-file", reviewed, "--denylist-file", denylist)
    assert result.returncode == 1
    assert result.stdout == "guide.txt:1:credential-token\nguide.txt:1:denylist-value\n"
    assert_private(result, (private, token))


@pytest.mark.parametrize("value", ["https://user:pass@example.invalid", "postgres://user:password@example.invalid/db",
                                  "https://${USER}:${PASSWORD}@example.invalid", "https://user:YOUR_PASSWORD@example.invalid"])
def test_url_userinfo_placeholders_are_allowed(repo, value):
    track(repo, "guide.txt", value)
    result = run(repo)
    assert result.returncode == 0 and result.stdout == result.stderr == ""


@pytest.mark.parametrize("value", ["None", "", "not-applicable", "null", "undefined",
                                  "YOUR_SYNTHETIC_API_KEY", "example-api-key-for-tests"])
def test_explicit_unknown_and_placeholder_assignment_values_are_allowed(repo, value):
    track(repo, "fixture.txt", 'api_key = "' + value + '"')
    result = run(repo)
    assert result.returncode == 0 and result.stdout == result.stderr == ""


@pytest.mark.parametrize("text", ['api_key = "' + "Q" * 24 + '"', 'password = "' + "Q7r2W9p4" + '"',
                                   'api_key = "' + "fake-key" + '"', 'api_key = "' + "NoneNone" + '"',
                                   "Bearer " + "Q" * 24,
                                   "Bearer " + "Q7r2W9p4"])
def test_assignment_candidate_requires_exact_manual_review(repo, tmp_path, text):
    track(repo, "tests/fixture.txt", text)
    result = run(repo)
    assert result.returncode == 1
    assert result.stdout == "tests/fixture.txt:1:credential-assignment-candidate\n"
    reviewed = review_file(tmp_path, "tests/fixture.txt", 1, text, "credential-assignment-candidate")
    result = run(repo, "--review-file", reviewed)
    assert result.returncode == 0 and result.stdout == result.stderr == ""
    assert_private(result, (text,))


@pytest.mark.parametrize("wrapper", ['api_key = "{}"', "Bearer {}"])
def test_assignment_review_cannot_suppress_known_token_or_denylist(repo, tmp_path, wrapper):
    token = "ghp_" + "W" * 36
    text = wrapper.format(token)
    track(repo, "tests/fixture.txt", text)
    reviewed = review_file(tmp_path, "tests/fixture.txt", 1, text, "credential-assignment-candidate")
    denylist = tmp_path / "denylist.json"
    denylist.write_text(json.dumps({"terms": [token]}))
    result = run(repo, "--review-file", reviewed, "--denylist-file", denylist)
    assert result.returncode == 1
    assert result.stdout == "tests/fixture.txt:1:credential-token\ntests/fixture.txt:1:denylist-value\n"
    assert_private(result, (token,))


def test_default_current_tree_does_not_scan_deleted_artifact(repo):
    path = track(repo, "driver.log", "synthetic artifact")
    path.unlink()
    result = run(repo)
    assert result.returncode == 0 and result.stdout == result.stderr == ""


@pytest.mark.parametrize("name", [".env.example", ".env.template", ".env.sample"])
def test_template_files_still_receive_content_checks(repo, name):
    track(repo, name, 'api_key = "${TOKEN}"')
    assert run(repo, "--staged").returncode == 0
    track(repo, name, 'api_key = "' + "Q" * 24 + '"')
    assert run(repo, "--staged").returncode == 1
