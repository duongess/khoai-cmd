"""Check proposed prompt bytes against shared fixtures and the native renderer."""

from pathlib import Path
import subprocess
import sys


FIELDS = ("system", "context", "template", "query", "target", "expected")


def load_fixture(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != len(FIELDS):
        raise AssertionError(f"{path}: expected {len(FIELDS)} lines, got {len(lines)}")
    values = {}
    for field, line in zip(FIELDS, lines, strict=True):
        prefix = field + "="
        if not line.startswith(prefix):
            raise AssertionError(f"{path}: expected {prefix}")
        values[field] = line[len(prefix):]
    if any(not values[field] for field in ("template", "query", "target")):
        raise AssertionError(f"{path}: template, query, and target must be nonempty")
    values["expected"] = values["expected"].replace("\\n", "\n")
    return values


def render(values: dict[str, str]) -> bytes:
    text = (
        (values["system"] + "\n" if values["system"] else "")
        + ("<|context|>" + values["context"] if values["context"] else "")
        + "<|template|>" + values["template"]
        + "<|query|>" + values["query"]
        + "<|response|>" + values["target"] + "<|eos|>"
    )
    return text.encode("utf-8")


def main(native: Path, cli: Path, fixture_dir: Path) -> None:
    fixtures = sorted(fixture_dir.glob("prompt_contract_*.fixture"))
    if len(fixtures) != 3:
        raise AssertionError(f"expected three fixtures, found {len(fixtures)}")
    for fixture in fixtures:
        values = load_fixture(fixture)
        expected = values["expected"].encode("utf-8")
        python_bytes = render(values)
        assert python_bytes == expected, f"{fixture.name}: Python differs from golden bytes"
        native_bytes = subprocess.check_output([str(native), str(fixture)])
        cli_args = [str(cli), "--print-prompt"]
        for field in ("system", "context", "template", "query", "target"):
            cli_args.extend(["--" + field, values[field]])
        cli_bytes = subprocess.check_output(cli_args)
        assert native_bytes == expected, f"{fixture.name}: C++ differs from golden bytes"
        assert python_bytes == native_bytes, f"{fixture.name}: Python/C++ byte mismatch"
        assert python_bytes == cli_bytes, f"{fixture.name}: Python/CLI byte mismatch"


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: test_prompt_contract.py NATIVE_RENDERER KHOAI_QUERY FIXTURE_DIR")
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
