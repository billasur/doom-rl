"""Build and run the pinned OBSIDIAN generator on Modal CPU."""

import subprocess
from pathlib import Path

import modal

REVISION = "cdb1b64dcca39483e1dc78ec9d33b3ef9e0594f3"
SOURCE = "/opt/obsidian"
POOL = "obsidian_v20_compact"
MAX_SECTORS = 2048
VOLUME = modal.Volume.from_name("doom-rl-vol-v2", version=2)
app = modal.App("doom-rl-obsidian")
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git", "g++", "make", "cmake", "flex", "zlib1g-dev", "libsdl2-2.0-0", "libfluidsynth3", "libgl1")
    .run_commands(
        f"git init {SOURCE} && git -C {SOURCE} fetch --depth=1 "
        f"https://github.com/obsidian-level-maker/Obsidian.git {REVISION} "
        f"&& git -C {SOURCE} checkout --detach FETCH_HEAD",
        f"cmake -S {SOURCE} -B /tmp/ob-build -DCMAKE_BUILD_TYPE=Release -DCONSOLE_ONLY=ON",
        "cmake --build /tmp/ob-build --target obsidian -j 4 && rm -rf /tmp/ob-build",
    )
)


def build_wad(folder, seed, length, size):
    folder.mkdir()
    wad = folder / "generated.wad"
    log = folder / "obsidian.log"
    command = [f"{SOURCE}/obsidian", "--install", SOURCE, "--home", str(folder),
               "--log", str(log), "--batch", str(wad), "game=doom2", "port=boom",
               f"length={length}", f"seed={seed}", "@ui_arch", f"float_size={size}"]
    result = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=300)
    if result.returncode or not wad.is_file():
        details = log.read_text(errors="replace")[-3500:] if log.exists() else ""
        raise RuntimeError(f"OBSIDIAN seed {seed} failed: {result.stdout[-1500:]} {result.stderr[-1500:]} {details}")
    return wad


@app.function(image=image, volumes={"/data": VOLUME}, cpu=8, memory=8192, timeout=1200, scaledown_window=2)
def generate_pool():
    import hashlib
    import json
    import re
    import shutil
    import struct
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    VOLUME.reload()
    destination = Path("/data/map_pools") / POOL
    if (destination / "manifest.json").is_file():
        return json.loads((destination / "manifest.json").read_text())

    def unpack(path):
        raw = path.read_bytes()
        magic, count, directory = struct.unpack_from("<4sii", raw)
        if magic != b"PWAD":
            raise ValueError(f"{path} is not a PWAD")
        lumps = []
        for i in range(count):
            offset, size, name = struct.unpack_from("<ii8s", raw, directory + 16 * i)
            lumps.append((name.rstrip(b"\0"), raw[offset:offset + size]))
        markers = [i for i, (name, _) in enumerate(lumps[:-1])
                   if re.fullmatch(rb"MAP\d\d", name) and lumps[i + 1][0] == b"THINGS"]
        map_lumps = {b"THINGS", b"LINEDEFS", b"SIDEDEFS", b"VERTEXES", b"SEGS", b"SSECTORS",
                     b"NODES", b"SECTORS", b"REJECT", b"BLOCKMAP", b"ZNODES", b"BEHAVIOR", b"SCRIPTS"}
        maps = {}
        consumed = set()
        for i in markers:
            end = i + 1
            while end < len(lumps) and lumps[end][0] in map_lumps:
                end += 1
            consumed.update(range(i, end))
            maps[lumps[i][0].decode()] = lumps[i:end]
        globals_ = [lump for i, lump in enumerate(lumps) if i not in consumed]
        return maps, globals_

    def write(path, lumps):
        directory, body = bytearray(), bytearray()
        for name, data in lumps:
            directory.extend(struct.pack("<ii8s", len(body) + 12, len(data), name))
            body.extend(data)
        path.write_bytes(struct.pack("<4sii", b"PWAD", len(lumps), len(body) + 12) + body + directory)

    def fingerprint(lumps):
        digest = hashlib.sha256()
        for name, data in lumps[1:]:
            if name in (b"THINGS", b"LINEDEFS", b"SIDEDEFS", b"VERTEXES", b"SECTORS"):
                digest.update(struct.pack("<8sI", name, len(data)))
                digest.update(data)
        return digest.hexdigest()

    with tempfile.TemporaryDirectory(prefix="doom-obsidian-") as tmp:
        scratch = Path(tmp)
        output = scratch / "pool"
        for folder in ("train/packs", "train/wads", "eval"):
            (output / folder).mkdir(parents=True)
        train_seeds = list(range(420001, 420017))
        eval_seeds = list(range(950001, 950019))

        def generate(job):
            split, seed = job
            size = 16 + 2 * (seed % 3)
            wad = build_wad(scratch / str(seed), seed, "game" if split == "train" else "single", size)
            maps, globals_ = unpack(wad)
            expected = 32 if split == "train" else 1
            if len(maps) != expected:
                raise ValueError(f"Seed {seed} generated {len(maps)} maps, expected {expected}")
            print(f"{split} seed {seed}: {len(maps)} maps", flush=True)
            return split, seed, maps, globals_

        split_rows = {"train": [], "eval": []}
        jobs = [("eval", seed) for seed in eval_seeds] + [("train", seed) for seed in train_seeds]
        seen = set()
        duplicates, oversized = [], []
        packs = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            generated = pool.map(generate, jobs)
            for split, seed, maps, globals_ in generated:
                if split == "eval" and len(split_rows[split]) == 12:
                    continue
                pack = f"packs/seed_{seed}.wad"
                retained = []
                for name, lumps in maps.items():
                    sectors = len(dict(lumps)[b"SECTORS"]) // 26
                    if sectors > MAX_SECTORS:
                        oversized.append(f"{seed}/{name}")
                        continue
                    digest = fingerprint(lumps)
                    if digest in seen:
                        duplicates.append(f"{seed}/{name}")
                        continue
                    seen.add(digest)
                    filename = f"seed_{seed}_{name.lower()}.wad"
                    relative = f"wads/{filename}" if split == "train" else filename
                    write(output / split / relative, [*lumps, *globals_])
                    row = dict(wad=relative, map=name, seed=seed, fingerprint=digest, sectors=sectors)
                    if split == "train":
                        row["pack"] = pack
                        retained.extend(lumps)
                    split_rows[split].append(row)
                if retained:
                    write(output / "train" / pack, [*retained, *globals_])
                    packs += 1
        if len(split_rows["eval"]) != 12:
            raise ValueError(f"Only {len(split_rows['eval'])} unique holdout maps under the sector limit")
        if len(split_rows["train"]) < 400:
            raise ValueError(f"Only {len(split_rows['train'])} unique training maps; duplicates: {duplicates}")
        for split, rows in split_rows.items():
            (output / split / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
        summary = dict(revision=REVISION, train_wads=len(split_rows["train"]),
                       train_packs=packs, eval_wads=len(split_rows["eval"]), duplicates_removed=duplicates,
                       oversized_removed=oversized, max_sectors=MAX_SECTORS,
                       largest_train_map=max(row["sectors"] for row in split_rows["train"]),
                       largest_eval_map=max(row["sectors"] for row in split_rows["eval"]),
                       volume_path=destination.relative_to("/data").as_posix())
        shutil.copytree(output, destination, dirs_exist_ok=True)
        pending = destination / "manifest.json.tmp"
        pending.write_text(json.dumps(summary, indent=2) + "\n")
        pending.replace(destination / "manifest.json")
        VOLUME.commit()
        print(json.dumps(summary), flush=True)
        return summary


@app.function(image=image, volumes={"/data": VOLUME}, cpu=1, memory=512, timeout=150, scaledown_window=2)
def audit_sector_counts(pool_name: str = POOL):
    import json
    import struct
    from collections import defaultdict

    VOLUME.reload()
    root = Path("/data/map_pools") / pool_name
    result = {}
    for split in ("train", "eval"):
        folder = root / split
        rows = json.loads((folder / "manifest.json").read_text())
        by_wad = defaultdict(list)
        for row in rows:
            by_wad[row.get("pack", row["wad"])].append(row)
        counts = {}
        for relative, entries in by_wad.items():
            with (folder / relative).open("rb") as stream:
                _, count, directory = struct.unpack("<4sii", stream.read(12))
                stream.seek(directory)
                names_and_sizes = [(name.rstrip(b"\0").decode(), size) for _, size, name
                                   in struct.iter_unpack("<ii8s", stream.read(count * 16))]
            indices = {name: index for index, (name, _) in enumerate(names_and_sizes) if name.startswith("MAP")}
            for row in entries:
                index = indices[row["map"]]
                map_lumps = dict(names_and_sizes[index + 1:index + 11])
                counts[row["wad"]] = map_lumps["SECTORS"] // 26
        oversized = {name: count for name, count in counts.items() if count > 2048}
        result[split] = dict(count=len(counts), max_sectors=max(counts.values()), oversized=oversized)
    print(json.dumps(result), flush=True)
    return result
