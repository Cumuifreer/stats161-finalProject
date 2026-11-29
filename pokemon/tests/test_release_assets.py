from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

import pytest

from pokemon_agent import release_assets as assets


def test_release_install_validates_project_and_pinned_upstreams_before_publish(tmp_path, monkeypatch):
    project_file = "checkpoints/model.pt"
    ace_file = "fixtures/ace-trainer/source.py"
    quicksilver_file = "fixtures/quicksilver/pokemon/sim/package-lock.json"
    expected = {project_file: b"test weights", ace_file: b"test source\n",
                quicksilver_file: b"{\r\n}\r\n"}
    manifest = {name: {"sha256": sha256(data).hexdigest()} for name, data in expected.items()}
    manifest[ace_file]["ace_fixture"] = "subdir/source.py"
    monkeypatch.setattr(assets, "files", lambda: manifest)

    checked_out = tmp_path / "champion"
    project_path = checked_out / project_file
    project_path.parent.mkdir(parents=True)
    project_path.write_bytes(expected[project_file])
    monkeypatch.setattr(assets, "PROJECT_ASSETS", checked_out)
    bundle = tmp_path / "project.zip"
    assets.pack_project(checked_out, bundle)
    monkeypatch.setattr(assets, "PROJECT_SHA256", assets.digest(bundle))
    with ZipFile(bundle) as archive:
        assert archive.namelist() == [project_file]

    ace, quicksilver = assets.UPSTREAMS.values()
    urls = {}
    for (repo, commit), member, content in (
        (ace, "subdir/source.py", expected[ace_file]),
        (quicksilver, "pokemon/sim/package-lock.json", b"{\n}\n"),
    ):
        filename = repo.rsplit("/", 1)[-1]
        archive_path = tmp_path / f"{filename}.zip"
        with ZipFile(archive_path, "w") as archive:
            archive.writestr(f"{filename}-{commit}/{member}", content)
            archive.writestr(f"{filename}-{commit}/ignored", b"extra upstream file")
        urls[f"https://codeload.github.com/{repo}/zip/{commit}"] = archive_path

    downloads = []

    def download(url, destination):
        downloads.append(url)
        return Path(copyfile(urls[url], destination))

    monkeypatch.setattr(assets, "_download", download)
    target = tmp_path / "installed"
    wrong_bundle = tmp_path / "bad.zip"
    wrong_bundle.write_bytes(b"invalid ZIP")
    with pytest.raises(ValueError, match="Project release ZIP SHA-256 mismatch"):
        assets.install(target, wrong_bundle)
    assert not target.exists() and not downloads

    project_path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Release asset missing or changed"):
        assets.install(target)
    assert not target.exists() and not downloads
    project_path.write_bytes(expected[project_file])

    assets.install(target)
    assert downloads == list(urls)
    assert {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()} == set(expected)
    assets.verify(target)
    assets.install(target)
    assert downloads == list(urls)

    project_path.unlink()
    with pytest.raises(ValueError, match="Release asset missing or changed"):
        assets.install(target)
    legacy_target = tmp_path / "legacy"
    assets.install(legacy_target, bundle)
    assets.verify(legacy_target)
    assert downloads == list(urls) * 2
    project_path.write_bytes(expected[project_file])

    (target / ace_file).write_bytes(b"changed")
    with pytest.raises(ValueError, match="missing or changed"):
        assets.install(target)
    assert downloads == list(urls) * 2
    assert (target / ace_file).read_bytes() == b"changed"

    with ZipFile(urls[f"https://codeload.github.com/{ace[0]}/zip/{ace[1]}"], "w") as archive:
        archive.writestr(f"{ace[0].rsplit('/', 1)[-1]}-{ace[1]}/subdir/source.py", b"wrong upstream bytes")
    empty_target = tmp_path / "unpublished"
    with pytest.raises(ValueError, match="Release asset SHA-256 mismatch"):
        assets.install(empty_target)
    assert not empty_target.exists()
