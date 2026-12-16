#!/usr/bin/env python3
"""Download and verify the pinned EllSeg assets used by the SIIT-Chiba notebooks.

Usage (from the repository root):
    python external/download_ellseg.py
    python external/download_ellseg.py --zip
    python external/download_ellseg.py --verify-only

For offline use, extract the ZIP into the repository's external/ directory,
then run the --verify-only command. No third-party packages are required.
"""

import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import urllib.request
import zipfile


ELLSEG_COMMIT = "8f1ea13336fa9c662403bd5823ac13cc6a6dd632"
ELLSEG_BASE_URL = f"https://raw.githubusercontent.com/RSKothari/EllSeg/{ELLSEG_COMMIT}"
ELLSEG_ASSETS = {
    "models/RITnet_v3.py": "dfcf0b284fa57b78059ac3102706931a99f878f7c93644229bdee196908de0f2",
    "utils.py": "c99d282cf5c1c8cf656de8c73d78dedbaeaa94b7e34570e828de88f3eed35946",
    "weights/all.git_ok": "0b8d3f4c2c936de3950150d302f3608679874317862942e1ec53b21c33a03a1a",
    "License.md": "6e1a86ca45795c56b4afb0824832f3ad7dc410fac665431eb7b9373d6fdad0d6",
}
ASSET_SUBDIR = f"ellseg_assets_{ELLSEG_COMMIT[:8]}"
EXTERNAL_DIR = Path(__file__).resolve().parent
DEFAULT_ASSET_DIR = EXTERNAL_DIR / "ellseg_offline" / ASSET_SUBDIR
DEFAULT_ZIP_PATH = EXTERNAL_DIR / "ellseg_iris_bbox_offline_bundle.zip"
CHUNK_SIZE = 1024 * 1024


def file_sha256(path):
    """Return the SHA-256 digest of a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path, expected):
    """Reject missing or modified files."""
    if not path.is_file():
        raise FileNotFoundError(f"Required asset not found: {path}")
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch: {path}\n"
            f"  Expected: {expected}\n"
            f"  Actual:   {actual}\n"
            "Existing files are not overwritten. Move the invalid file aside "
            "or select a new --asset-dir."
        )


def download_file(relative, expected, asset_dir, timeout):
    """Download to a temporary file, verify it, then publish it atomically."""
    target = asset_dir / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        verify_file(target, expected)
        print(f"[OK] Existing: {relative}")
        return

    request = urllib.request.Request(
        f"{ELLSEG_BASE_URL}/{relative}",
        headers={"User-Agent": "SIIT-Chiba-EllSeg-Downloader/1.0"},
    )
    temporary = None
    try:
        print(f"[DOWNLOAD] {relative}", flush=True)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with tempfile.NamedTemporaryFile(
                dir=target.parent,
                prefix=target.name + ".",
                suffix=".part",
                delete=False,
            ) as output:
                temporary = Path(output.name)
                for block in iter(lambda: response.read(CHUNK_SIZE), b""):
                    output.write(block)
        verify_file(temporary, expected)
        # Do not overwrite a file that appeared during the download.
        if target.exists() or target.is_symlink():
            verify_file(target, expected)
        else:
            os.replace(temporary, target)
        print(f"[OK] Verified: {relative}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare_assets(asset_dir, verify_only=False, timeout=60):
    """Verify cached assets and fetch only files that are missing."""
    # Check all existing files before making any downloads.
    for relative, expected in ELLSEG_ASSETS.items():
        target = asset_dir / relative
        if verify_only or target.exists() or target.is_symlink():
            verify_file(target, expected)
            print(f"[OK] Existing: {relative}")

    if not verify_only:
        for relative, expected in ELLSEG_ASSETS.items():
            target = asset_dir / relative
            if not target.exists():
                download_file(relative, expected, asset_dir, timeout)

    # Ensure the complete set is present and valid before returning.
    for relative, expected in ELLSEG_ASSETS.items():
        verify_file(asset_dir / relative, expected)


def create_zip(asset_dir, zip_path):
    """Package only the four verified assets in the expected offline layout."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists() or zip_path.is_symlink():
        raise FileExistsError(
            f"ZIP already exists: {zip_path}\n"
            "Choose another --zip-path or move the existing ZIP aside."
        )

    prefix = Path("ellseg_offline") / ASSET_SUBDIR
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=zip_path.parent, prefix=zip_path.name + ".", suffix=".part", delete=False
        ) as handle:
            temporary = Path(handle.name)
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for relative, expected in ELLSEG_ASSETS.items():
                source = asset_dir / relative
                verify_file(source, expected)
                archive.write(source, arcname=(prefix / relative).as_posix())

        # Check the actual archived contents, not just the original files.
        with zipfile.ZipFile(temporary, "r") as archive:
            for relative, expected in ELLSEG_ASSETS.items():
                digest = hashlib.sha256()
                with archive.open((prefix / relative).as_posix()) as handle:
                    for block in iter(lambda: handle.read(CHUNK_SIZE), b""):
                        digest.update(block)
                if digest.hexdigest() != expected:
                    raise ValueError(f"ZIP SHA-256 mismatch: {relative}")
        if zip_path.exists() or zip_path.is_symlink():
            raise FileExistsError(f"ZIP already exists: {zip_path}")
        os.replace(temporary, zip_path)
        print(f"[ZIP] {zip_path}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--asset-dir", type=Path, default=DEFAULT_ASSET_DIR,
                        help="Directory containing the four EllSeg assets (default: %(default)s)")
    parser.add_argument("--verify-only", action="store_true",
                        help="Verify local assets without accessing the network")
    parser.add_argument("--zip", action="store_true", help="Create an offline ZIP bundle")
    parser.add_argument("--zip-path", type=Path, default=None,
                        help="Output ZIP path (default: external/ellseg_iris_bbox_offline_bundle.zip); implies --zip")
    parser.add_argument("--timeout", type=int, default=60,
                        help="Network timeout in seconds (default: %(default)s)")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    asset_dir = args.asset_dir.expanduser().resolve()
    try:
        print(f"[COMMIT] {ELLSEG_COMMIT}")
        print(f"[ASSETS] {asset_dir}")
        prepare_assets(asset_dir, verify_only=args.verify_only, timeout=args.timeout)
        print("[SUCCESS] All four EllSeg assets passed SHA-256 verification.")
        if args.zip or args.zip_path is not None:
            zip_path = (args.zip_path or DEFAULT_ZIP_PATH).expanduser().resolve()
            create_zip(asset_dir, zip_path)
            print("[OFFLINE] Extract this ZIP into the repository's external/ directory.")
        print("[NOTEBOOK] Set ASSET_DIR to:")
        print(f"    Path({str(asset_dir)!r})")
        print("    ALLOW_DOWNLOAD = False")
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        print("If the network is unavailable, prepare the ZIP on a connected machine.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
