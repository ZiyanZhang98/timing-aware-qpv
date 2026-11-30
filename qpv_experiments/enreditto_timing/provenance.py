"""Source fingerprints across the separately installed runtime and research packages."""
import hashlib
from pathlib import Path

import qpv


def source_hashes():
    roots = {"qpv": Path(qpv.__file__).resolve().parent,
             "enreditto_timing": Path(__file__).resolve().parent}
    return {prefix + "/" + path.relative_to(root).as_posix():
            hashlib.sha256(path.read_bytes()).hexdigest()
            for prefix, root in roots.items() for path in sorted(root.rglob("*.py"))}


def verify_source_hashes(expected):
    """Reject changed sources, including historical files from before the split.

    Legacy manifests used core-relative paths and ton/... paths. Translate their
    location only; never rewrite a saved digest or waive a hash mismatch.
    """
    current = source_hashes()
    for name, digest in expected.items():
        key = name
        # These strings identify historical manifests, not active namespaces.
        for prefix in ("qpv_research/ton/", "qpv/ton/", "ton/", "qpv_research/"):
            if name.startswith(prefix):
                relative = name[len(prefix):]
                relative = {"model.py": "timing_model.py",
                            "study.py": "timing_study.py"}.get(relative, relative)
                key = "enreditto_timing/" + relative
                break
        else:
            if not name.startswith(("qpv/", "enreditto_timing/")):
                key = "qpv/" + name
        if current.get(key) != digest:
            raise ValueError("historical source differs: " + name)
