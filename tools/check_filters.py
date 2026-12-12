"""訳すかどうかの判定と、大文字の直し方の確認用。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ot.translate import _looping, normalize_case, worth_translating  # noqa: E402

for t in ["BACK WHERE IT BELONGS", "THE MEDIUM LIGHT TANK", "The SUBMARINES Might Be COMING SOON to War",
          "When The RAREST British Heavy Gets APHE", "TNT equivalent", "DOLLARplays", "mcontco(—", "O 0 71J-BGM",
          'DRED" OR', "Premium", "Unity", "+ Gemini", "M82 shot", "2; youtube.com/@DOLLARplays/videos", "Settings",
          "Cancel", "RARE", "HEAVY", "Made in India - Arjun Mkl", "ShellShock Live 2-Cr...", "Rental", "Math-Raku",
          "mini toroco ASMR", "QUEST COMPLETE", "Press E to continue", "HP 120 / 150", "X DOLLARplays - YouTube"]:
    print(worth_translating(t), repr(normalize_case(t)))
print(_looping("当社の" * 10), _looping("はい、はい"))
