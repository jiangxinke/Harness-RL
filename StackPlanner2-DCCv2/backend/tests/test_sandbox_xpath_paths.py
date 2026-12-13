"""Relative XML selectors must not be scanned as absolute host paths."""

from types import SimpleNamespace

import pytest

from deerflow.sandbox.local.local_sandbox import LocalSandbox, PathMapping
from deerflow.sandbox.tools import bash_tool, validate_local_bash_command_paths

THREAD_DATA = {
    "workspace_path": "/tmp/xpath-test/workspace",
    "uploads_path": "/tmp/xpath-test/uploads",
    "outputs_path": "/tmp/xpath-test/outputs",
}


@pytest.mark.parametrize(
    "command",
    [
        "python3 -c \"root.findall('.//link:definitionArc', ns)\"",
        "python3 - <<'PY'\nroot.findall('.//link:definitionArc', ns)\nPY",
        "python3 -c \"root.findall('.//link:definitionLink/link:definitionArc', ns)\"",
        "printf '%s' './/link:definitionArc'",
    ],
)
def test_relative_descendant_selector_is_not_an_absolute_path(command):
    validate_local_bash_command_paths(command, THREAD_DATA)


@pytest.mark.parametrize(
    "command",
    [
        "cat //etc/passwd",
        "cat ///etc/passwd",
        "python3 -c \"open('//etc/passwd').read()\"",
        "python3 - <<'PY'\nroot.findall('.//link:definitionArc', ns)\nopen('/etc/passwd').read()\nPY",
        "python3 - <<'PY'\nroot.findall('.//link:definitionArc', ns)\nopen('//etc/passwd').read()\nPY",
        "python3 -c \"root.findall('/etc/passwd')\"",
        'awk \'BEGIN {system("cat //etc/passwd"); print ".//link:definitionArc"}\'',
        "awk 'BEGIN {system(\"cat /etc/passwd # .//link:definitionArc\")}'",
        "cat /mnt/user-data/uploads/.//../outside.txt",
        "curl file:////etc/passwd",
    ],
)
def test_selector_does_not_hide_host_paths_or_executable_shell_text(command):
    with pytest.raises(PermissionError):
        validate_local_bash_command_paths(command, THREAD_DATA)


def test_native_bash_parses_namespaced_xml_without_changing_original(tmp_path, monkeypatch):
    original = b'<link:linkbase xmlns:link="http://www.xbrl.org/2003/linkbase" xmlns:xlink="http://www.w3.org/1999/xlink"><link:definitionLink><link:definitionArc xlink:from="axis" xlink:to="member" /></link:definitionLink></link:linkbase>'
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    evidence = uploads / "evidence.txt"
    evidence.write_bytes(original)
    data = {name: str(tmp_path / name.removesuffix("_path")) for name in THREAD_DATA}
    sandbox = LocalSandbox("local", [PathMapping("/mnt/user-data", str(tmp_path))])
    runtime = SimpleNamespace(state={"sandbox": {"sandbox_id": "local"}, "thread_data": data}, context={"thread_id": "xpath-test"})
    monkeypatch.setattr("deerflow.sandbox.tools.ensure_sandbox_initialized", lambda runtime: sandbox)
    monkeypatch.setattr("deerflow.sandbox.tools.is_host_bash_allowed", lambda: True)
    command = """python3 - <<'PY'
import xml.etree.ElementTree as ET
root = ET.parse('/mnt/user-data/uploads/evidence.txt').getroot()
ns = {'link': 'http://www.xbrl.org/2003/linkbase'}
arcs = root.findall('.//link:definitionArc', ns)
assert len(arcs) == 1
print(arcs[0].attrib['{http://www.w3.org/1999/xlink}to'])
PY"""
    result = bash_tool.func(runtime=runtime, description="Extract original XML relationship", command=command)
    assert result.strip() == "member"
    assert evidence.read_bytes() == original
