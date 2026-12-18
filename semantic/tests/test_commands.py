import sys
from types import SimpleNamespace

import agi2


def test_dispatch(monkeypatch):
    for name, module in agi2.COMMANDS.items():
        args = [name, "file.toml"]
        if name in ("beam", "generate"):
            args.append("a long prompt")
        def dispatch(target):
            assert target == "agi2_" + module
            return SimpleNamespace(main=lambda: sys.argv[1:])
        monkeypatch.setattr(agi2, "import_module", dispatch)
        original = sys.argv
        assert agi2.main(args) == args[1:]
        assert sys.argv is original
