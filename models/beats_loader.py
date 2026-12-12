"""Load the verified UniLM BEATs source in a private module namespace."""

import hashlib
import sys
from importlib.util import module_from_spec, spec_from_file_location
from types import ModuleType

from models.pretrained_resources import BEATS_SOURCE_ARTIFACTS, ensure_artifact


def _load_official_source():
    # The official standalone scripts import "backbone" and "modules" as
    # top-level names. Make just those two imports package-relative, without
    # modifying the downloaded files or appending a directory to sys.path.
    namespace = f"{__name__}._upstream"
    package = ModuleType(namespace)
    package.__path__ = []
    sys.modules[namespace] = package
    loaded = [namespace]
    try:
        for artifact in BEATS_SOURCE_ARTIFACTS:
            path = ensure_artifact(artifact, "beats")
            original = path.read_bytes()
            if hashlib.sha256(original).hexdigest() != artifact.sha256:
                raise ValueError(f"BEATs source changed after verification: {path}")
            source = original.replace(b"\nfrom backbone import ", b"\nfrom .backbone import ")
            source = source.replace(b"\nfrom modules import ", b"\nfrom .modules import ")
            name = f"{namespace}.{path.stem}"
            spec = spec_from_file_location(name, path)
            module = module_from_spec(spec)
            sys.modules[name] = module
            loaded.append(name)
            exec(compile(source, str(path), "exec"), module.__dict__)
    except BaseException:
        for name in reversed(loaded):
            del sys.modules[name]
        raise
    return sys.modules[f"{namespace}.BEATs"]


# This loader itself is imported only when the BEATs backend is initialized.
_official = _load_official_source()
BEATs = _official.BEATs
BEATsConfig = _official.BEATsConfig
