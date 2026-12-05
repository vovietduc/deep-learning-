"""Sinh bộ dữ liệu GIẢ (synthetic) theo đúng cấu trúc aclImdb để chạy smoke test/CI.

Dữ liệu này KHÔNG phải IMDb thật: câu được ghép ngẫu nhiên từ vài từ khoá tích cực/tiêu cực.
Mọi chỉ số tính trên dữ liệu này chỉ chứng minh code chạy được, không dùng làm kết quả báo cáo.
"""

import random
from pathlib import Path
from typing import Union

POS = "great wonderful amazing brilliant loved enjoyable superb fantastic touching masterpiece".split()
NEG = "terrible boring awful waste dull horrible worst disappointing poor mess".split()
NEUTRAL = ("the movie film plot actor story scene director acting ending characters script "
           "was is really quite this that with and but very it").split()


def _review(rng: random.Random, positive: bool) -> str:
    cues = POS if positive else NEG
    other = NEG if positive else POS
    words = [rng.choice(NEUTRAL) for _ in range(rng.randint(8, 40))]
    for _ in range(rng.randint(2, 4)):
        words.insert(rng.randrange(len(words) + 1), rng.choice(cues))
    if rng.random() < 0.1:  # chút nhiễu để không tách được hoàn hảo
        words.insert(rng.randrange(len(words) + 1), rng.choice(other))
    if rng.random() < 0.2:
        words.append("<br /><br />")
    return " ".join(words) + ("!" if positive and rng.random() < 0.3 else ".")


def make_sample_imdb(root: Union[str, Path], per_class: int = 100, seed: int = 0) -> Path:
    """Tạo root/{train,test}/{pos,neg}/<id>_<rating>.txt. Trả về root."""
    root = Path(root)
    rng = random.Random(seed)
    n = 0
    for split in ("train", "test"):
        for label, positive in (("neg", False), ("pos", True)):
            d = root / split / label
            d.mkdir(parents=True, exist_ok=True)
            for i in range(per_class):
                n += 1
                rating = rng.randint(7, 10) if positive else rng.randint(1, 4)
                (d / f"{n}_{rating}.txt").write_text(_review(rng, positive), encoding="utf-8")
    return root
