"""Install and verify the frozen full-champion assets."""

import argparse
from contextlib import ExitStack
from errno import EEXIST, ENOTEMPTY
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "release-assets.lock.json"
ARCHIVE_SHA256 = "bd9c24669d9718d608e3775ce6d199b8f763106f0f08ef03a859601b7b51ea8c"
PROJECT_TAG = "pokemon-champion-v1"
PROJECT_BUNDLE = f"{PROJECT_TAG}-assets.zip"
PROJECT_URL = f"https://github.com/Cumuifreer/stats161-finalProject/releases/download/{PROJECT_TAG}/{PROJECT_BUNDLE}"
PROJECT_SHA256 = "2eddf1bc62bd89e2064175e79ee82805c1022f11bbf83b7a13db4d703cfb8076"
UPSTREAMS = {
    "ace-trainer": ("holmjames/ace-trainer-claude", "b74574abb0c5cb26f3107a4d0a389c0dc25c2a52"),
    "quicksilver": ("abubakarsiddik31/quicksilver-hok", "198ee85c350ef06e0239afe8ae83563f3035da43"),
}


def asset_root():
    return Path(os.environ.get("POKEMON_RELEASE_ASSETS") or PROJECT / "release-assets").expanduser().resolve()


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


def _project_names(manifest):
    return sorted(name for name in manifest if not name.startswith("fixtures/"))


def pack_project(root, destination):
    verify(root)
    with ZipFile(destination, "x") as output:
        for name in _project_names(files()):
            output.writestr(ZipInfo(name), (root / name).read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)


def _download(url, destination):
    request = Request(url, headers={"User-Agent": "stats161-pokemon-assets"})
    with urlopen(request, timeout=30) as response, destination.open("xb") as out:
        copyfileobj(response, out)
    return destination


def install(root, bundle=None):
    if root.exists():
        verify(root)
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    manifest = files()
    with TemporaryDirectory(prefix=".pokemon-assets-", dir=root.parent) as directory, ExitStack() as stack:
        work = Path(directory)
        if bundle is None:
            try:
                bundle = _download(PROJECT_URL, work / PROJECT_BUNDLE)
            except HTTPError as error:
                if error.code == 404:
                    raise ValueError(f"{PROJECT_BUNDLE} is unavailable on GitHub Releases") from error
                raise
        if digest(bundle) != PROJECT_SHA256:
            raise ValueError("Project release ZIP SHA-256 mismatch")
        project = stack.enter_context(ZipFile(bundle))
        if sorted(project.namelist()) != _project_names(manifest):
            raise ValueError("Unexpected files in the project release ZIP")
        upstreams = {}
        for name, (repo, commit) in UPSTREAMS.items():
            source = _download(f"https://codeload.github.com/{repo}/zip/{commit}", work / f"{name}.zip")
            upstreams[name] = (stack.enter_context(ZipFile(source)), f"{repo.rsplit('/', 1)[-1]}-{commit}/")

        staged = work / "release-assets"
        for name, entry in manifest.items():
            if name.startswith("fixtures/"):
                _, fixture, relative = name.split("/", 2)
                archive, prefix = upstreams[fixture]
                data = archive.read(prefix + entry.get("ace_fixture", relative))
                if fixture == "quicksilver" and sha256(data).hexdigest() != entry["sha256"]:
                    # The frozen Windows fixture includes CRLF copies of upstream files.
                    data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            else:
                data = project.read(name)
            if sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"Release asset SHA-256 mismatch: {name}")
            target = staged / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        try:
            staged.rename(root)
        except OSError as error:
            if error.errno not in (EEXIST, ENOTEMPTY):
                raise
            verify(root)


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
                           ("pack-project", ("directory", "bundle")), ("verify", ("directory",))):
        operation = operations.add_parser(command)
        for name in names:
            operation.add_argument(name, type=Path)
        if command == "pack":
            operation.add_argument("--ace-fixture", type=Path)
    install_parser = operations.add_parser("install", help=f"Install assets for {PROJECT_TAG}")
    install_parser.add_argument("--directory", type=Path, default=asset_root())
    install_parser.add_argument("--bundle", type=Path, help="Use a local copy of the pinned project release ZIP")
    args = parser.parse_args()
    try:
        if args.command == "pack":
            pack(args.archive, args.bundle, args.ace_fixture)
            print(f"{digest(args.bundle)}  {args.bundle}")
        elif args.command == "pack-project":
            pack_project(args.directory, args.bundle)
            print(f"{digest(args.bundle)}  {args.bundle}")
        elif args.command == "unpack":
            unpack(args.bundle, args.directory)
            print(f"Verified and extracted {len(files())} frozen assets")
        elif args.command == "install":
            install(args.directory, args.bundle)
            print(f"Verified {len(files())} frozen assets in {args.directory}")
        else:
            verify(args.directory)
            print(f"Verified {len(files())} frozen assets")
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
