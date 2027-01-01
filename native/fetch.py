#!/usr/bin/env python3
"""Download llama.cpp's own release files and lay them out for the LlamaFFM jar.

    python3 native/fetch.py                 the build in native/llama-cpp.json
    python3 native/fetch.py --build 13800   switch to another build first
    python3 native/fetch.py --platform linux-x64

The libraries go to native/libs, which Maven adds to the jar when it exists.
Only the Python standard library is needed.
"""
import argparse
import fnmatch
import hashlib
import io
import json
import pathlib
import shutil
import sys
import tarfile
import urllib.request
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
PIN = HERE / "llama-cpp.json"
LIBS = HERE / "libs"
RELEASES = "https://github.com/ggml-org/llama.cpp/releases/download"

# Platform: release file, libraries to load in this order, other files to include.
# libmtmd, for images and audio, is loaded only when it is used.
# A file is stored under the name that the other libraries ask for.
LINUX = (["libggml-base.so.1", "libggml.so.1", "libllama.so.1"], ["libggml-cpu-*.so", "libggml-vulkan.so", "libmtmd.so.?"])
PLATFORMS = {
    "linux-x64": ("bin-ubuntu-vulkan-x64.tar.gz", *LINUX),
    "linux-arm64": ("bin-ubuntu-vulkan-arm64.tar.gz", *LINUX),
    "macos-arm64": ("bin-macos-arm64.tar.gz",
                    ["libggml-base.1.dylib", "libggml-cpu.1.dylib", "libggml-blas.1.dylib", "libggml-metal.1.dylib",
                     "libggml-rpc.1.dylib", "libggml.1.dylib", "libllama.1.dylib"], ["libmtmd.?.dylib"]),
    # Windows does not look for dependencies next to a library, so libomp.dll is loaded explicitly too
    "windows-x64": ("bin-win-vulkan-x64.zip", ["libomp.dll", "ggml-base.dll", "ggml.dll", "llama.dll"],
                    ["ggml-cpu-*.dll", "ggml-vulkan.dll", "mtmd.dll"]),
    "windows-arm64": ("bin-win-cpu-arm64.zip", ["libomp.dll", "ggml-base.dll", "ggml.dll", "llama.dll"],
                      ["ggml-cpu.dll", "mtmd.dll"]),
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_archive(name, data):
    """Return {file name: content}, with links resolved to the content they point to."""
    if name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return {pathlib.PurePosixPath(i.filename).name: archive.read(i) for i in archive.infolist() if not i.is_dir()}
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        return {pathlib.PurePosixPath(m.name).name: archive.extractfile(m).read()
                for m in archive.getmembers() if m.isfile() or m.issym()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", type=int, help="llama.cpp build number to switch to, updates llama-cpp.json")
    parser.add_argument("--platform", action="append", choices=PLATFORMS, help="fetch only this platform")
    args = parser.parse_args()

    pin = json.loads(PIN.read_text())
    switching = args.build is not None and args.build != pin["build"]
    if switching:
        if args.platform:
            sys.exit("Fetch all platforms when switching builds, so that every checksum is updated.")
        pin = {"build": args.build, "sha256": {}}

    shutil.rmtree(LIBS, ignore_errors=True)
    for platform in args.platform or PLATFORMS:
        archive_name, load, others = PLATFORMS[platform]
        url = f"{RELEASES}/b{pin['build']}/llama-b{pin['build']}-{archive_name}"
        print(f"{platform}: {url}")
        with urllib.request.urlopen(url) as response:
            data = response.read()
        if switching:
            pin["sha256"][archive_name] = sha256(data)
        elif sha256(data) != pin["sha256"][archive_name]:
            sys.exit(f"{archive_name} does not match the checksum in {PIN.name}")

        files = read_archive(archive_name, data)
        names = load + sorted(n for n in files if any(fnmatch.fnmatchcase(n, p) for p in others))
        missing = [n for n in load if n not in files] + [p for p in others if not fnmatch.filter(names, p)]
        if missing:
            sys.exit(f"{archive_name} has no {', '.join(missing)}: llama.cpp changed its release files, update PLATFORMS")

        target = LIBS / "ffm" / "llama" / "native" / platform
        target.mkdir(parents=True)
        for name in names:
            (target / name).write_bytes(files[name])
        for name in files:
            if name.startswith("LICENSE"):
                (target / name).write_bytes(files[name])
        # Read by NativeLibrary.java: checksum, size, whether to load it, name
        (target / "files.txt").write_text("".join(
            f"{sha256(files[n])} {len(files[n])} {'load' if n in load else 'keep'} {n}\n" for n in names), newline="\n")

    # The Windows files do not all come with llama.cpp's own license
    shutil.copy(HERE / "LICENSE-llama.cpp", LIBS / "ffm" / "llama" / "native" / "LICENSE-llama.cpp")
    if switching:
        PIN.write_text(json.dumps(pin, indent=2) + "\n")
        print(f"Updated {PIN.name} to b{args.build}. Check the struct layouts in LlamaBindings and the README.")


if __name__ == "__main__":
    main()
