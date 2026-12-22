from pathlib import Path

import requests


def download(url: str, out_dir: Path) -> Path:
    path = Path(out_dir) / url.rsplit('/', 1)[-1]
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + '.part')
    with requests.get(url, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        with part.open('wb') as handle:
            [handle.write(chunk) for chunk in response.iter_content(1 << 20)]
    part.replace(path)
    return path
