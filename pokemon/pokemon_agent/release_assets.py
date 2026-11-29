"""Verify and extract the portable assets for the frozen Windows handoff."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "release-assets.lock.json"
ARCHIVE_SHA256 = "bd9c24669d9718d608e3775ce6d199b8f763106f0f08ef03a859601b7b51ea8c"


def digest(path):
    with path.open("rb") as source:
        return sha256(source.read()).hexdigest()


def files():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def verify(root):
    for name, entry in files().items():
        path = root / name
        if not path.is_file() or digest(path) != entry["sha256"]:
            raise ValueError(f"Release asset missing or changed: {name}")


def pack(archive, destination, ace_fixture):
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError("Expected the verified full-tested 82.23% archive")
    with ZipFile(archive) as anchor, ZipFile(destination, "x") as output:
        for name, entry in sorted(files().items()):
            if source := entry.get("ace_fixture"):
                if ace_fixture is None:
                    raise ValueError("Provide the frozen Ace Trainer fixture via --ace-fixture")
                data = (ace_fixture / source).read_bytes()
            else:
                data = anchor.read(entry["source"])
            if sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"Release source does not match: {name}")
            output.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=9)


def unpack(bundle, root):
    manifest = files()
    with ZipFile(bundle) as source:
        if sorted(source.namelist()) != sorted(manifest):
            raise ValueError("Unexpected files in the release bundle")
        verified = {}
        for name, entry in manifest.items():
            data = source.read(name)
            if sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"Transfer checksum mismatch: {name}")
            verified[name] = data
    root.mkdir()
    for name, data in verified.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="command", required=True)
    for command, names in (("pack", ("archive", "bundle")), ("unpack", ("bundle", "directory")),
                           ("verify", ("directory",))):
        operation = operations.add_parser(command)
        for name in names:
            operation.add_argument(name, type=Path)
        if command == "pack":
            operation.add_argument("--ace-fixture", type=Path)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.archive, args.bundle, args.ace_fixture)
        print(f"{digest(args.bundle)}  {args.bundle}")
    elif args.command == "unpack":
        unpack(args.bundle, args.directory)
        print(f"Verified and extracted {len(files())} frozen assets")
    else:
        verify(args.directory)
        print(f"Verified {len(files())} frozen assets")


if __name__ == "__main__":
    main()
