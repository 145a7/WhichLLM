"""用当前解释器安装依赖，绕过 Windows 上 pip 临时目录的 ACL 问题。"""

import os
import sys
import tempfile
import uuid


def _plain_mkdtemp(suffix=None, prefix=None, dir=None):
    base = dir or tempfile.gettempdir()
    path = os.path.join(base, (prefix or "tmp") + uuid.uuid4().hex + (suffix or ""))
    os.makedirs(path, exist_ok=True)
    return path


tempfile.mkdtemp = _plain_mkdtemp
tempfile.TemporaryDirectory._mkdtemp = staticmethod(_plain_mkdtemp)

from pip._internal.cli.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
