import difflib
import os
import stat
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

SKIP = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".ssh",
    ".aws",
    ".gnupg",
    ".cache",
    ".pytest_cache",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "credentials.json",
    "id_rsa",
    "id_ed25519",
    "desktop.ini",
    "autorun.inf",
}


def clean(text):
    return "".join(c if c.isprintable() or c in "\n\t" else repr(c)[1:-1] for c in text)


@contextmanager
def workspace(files):
    with TemporaryDirectory(dir="/tmp") as folder:
        root = Path(folder)
        for name, body in files.items():
            path = root / validate_path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body)
        yield root


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_path(name):
    p = Path(name)
    require(
        name
        and name == str(p)
        and p.parts
        and not p.is_absolute()
        and ".." not in p.parts
        and name.isprintable()
        and "\\" not in name,
        "Use a relative path inside the workspace.",
    )
    require(
        all(part.lower() not in SKIP and not part.startswith(".") for part in p.parts),
        "Hidden files and excluded paths are unavailable.",
    )
    return p


def snapshot(root, target=None):
    p = validate_path(target) if target is not None else Path(".")
    require(not root.is_symlink() and (root / p.parent).is_dir(), "Choose an existing workspace folder.")
    for component in [p, *p.parents]:
        require(not (root / component).is_symlink(), "Cannot write through a link.")
    files, size = {}, 0
    for base, dirs, names in os.walk(root):
        dirs[:] = [
            d
            for d in dirs
            if not d.startswith(".") and d.lower() not in SKIP and not (Path(base) / d).is_symlink()
        ]
        for name in names:
            if name.startswith(".") or name.lower() in SKIP:
                continue
            path = Path(base) / name
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                continue
            size += info.st_size
            require(
                size <= 16 * 1024**2 and len(files) < 512,
                "Import a smaller workspace (16 MiB, 512 files).",
            )
            files[str(path.relative_to(root))] = (path.read_bytes(), stat.S_IMODE(info.st_mode))
    if target is None:
        return files
    require(not (root / p).exists() or target in files, "Choose a regular file without hard links.")
    old = files.get(target, (b"", 0))[0]
    require(len(old) <= 32768 and b"\0" not in old, "The target must be text under 32 KiB.")
    old.decode("utf8")
    return files


def preview(files, name, body):
    old = files.get(name, (b"", 0))[0].decode()

    def lines(text):
        return [
            s if s.endswith("\n") else s + "\n\\ No newline at end of file\n"
            for s in text.splitlines(keepends=True)
        ]

    return "".join(
        difflib.unified_diff(
            lines(old), lines(body), fromfile=name if name in files else "/dev/null", tofile=name
        )
    )


def install(root, files, name, data):
    target = root / name
    mode = files[name][1] & 0o777 if name in files else 0o600
    with NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fchmod(f.fileno(), mode)
            if name in files:
                tmp.replace(target)
            else:
                os.link(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)


def publish_all(root, files, edits):
    for name in edits:
        require(snapshot(root, name) == files, "Workspace changed since preview. Request a new diff.")
    applied = []
    try:
        for name, body in edits.items():
            install(root, files, name, body.encode())
            applied.append(name)
        for name, body in edits.items():
            require(
                (root / name).read_bytes() == body.encode(), f"Write verification failed for {name}."
            )
    except (OSError, ValueError):
        for name in reversed(applied):
            if name in files:
                install(root, files, name, files[name][0])
            else:
                (root / name).unlink()
        raise
