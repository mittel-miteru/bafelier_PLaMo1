"""訳の記憶（翻訳メモリ）。一度訳した文をファイル（SQLite）に残し、次に起動したときも即座に出す。

- 保存先: アプリのフォルダの cache/translations.sqlite
- 上限: 既定 1GB。超えたら、長く使っていない訳から消す
- モデルごとに分ける（モデルを入れ替えたら、古いモデルの訳は使わない）
- 引き方は 2 通り: 前後の文脈まで同じもの → なければ同じ文（文脈違い）のもの
"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

DEFAULT_MAX_BYTES = 1 << 30


class TranslationMemory:
    def __init__(self, path: Path, model: str, max_bytes: int = DEFAULT_MAX_BYTES):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)   # 初めての環境では cache/ がまだ無い
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.max_bytes = max_bytes
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;
            CREATE TABLE IF NOT EXISTS tm (
                model TEXT NOT NULL, ctx TEXT NOT NULL, src TEXT NOT NULL, tr TEXT NOT NULL,
                used INTEGER NOT NULL, PRIMARY KEY (model, ctx, src));
            CREATE INDEX IF NOT EXISTS tm_src ON tm (model, src);
            CREATE INDEX IF NOT EXISTS tm_used ON tm (used);
        """)
        self._pending = 0
        self._last_commit = time.time()
        self._writes_since_check = 0

    @staticmethod
    def _ctx(before, after) -> str:
        return "\x1f".join(before) + "\x1e" + "\x1f".join(after)

    def get(self, before, src, after) -> str | None:
        with self.lock:
            row = self.db.execute("SELECT tr FROM tm WHERE model=? AND ctx=? AND src=?",
                                  (self.model, self._ctx(before, after), src)).fetchone()
            if row is None:
                row = self.db.execute("SELECT tr FROM tm WHERE model=? AND src=? ORDER BY used DESC LIMIT 1",
                                      (self.model, src)).fetchone()
            if row is not None:
                self.db.execute("UPDATE tm SET used=? WHERE model=? AND src=?", (int(time.time()), self.model, src))
                self._tick()
            return row[0] if row else None

    def put(self, before, src, after, tr: str) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO tm VALUES (?,?,?,?,?)",
                            (self.model, self._ctx(before, after), src, tr, int(time.time())))
            self._writes_since_check += 1
            self._tick()
            if self._writes_since_check >= 2000:
                self._writes_since_check = 0
                self._trim()

    def _tick(self):
        """書き込みはまとめて確定する（1 件ごとだと遅い）。"""
        self._pending += 1
        if self._pending >= 50 or time.time() - self._last_commit > 5:
            self.db.commit()
            self._pending = 0
            self._last_commit = time.time()

    def size_bytes(self) -> int:
        pc = self.db.execute("PRAGMA page_count").fetchone()[0]
        ps = self.db.execute("PRAGMA page_size").fetchone()[0]
        return pc * ps

    def _trim(self):
        """上限を超えていたら、長く使っていない訳から消して、上限の 9 割まで減らす。"""
        size = self.size_bytes()
        if size <= self.max_bytes:
            return
        n = self.db.execute("SELECT COUNT(*) FROM tm").fetchone()[0]
        keep = int(n * self.max_bytes * 0.9 / size)
        self.db.execute("DELETE FROM tm WHERE rowid IN (SELECT rowid FROM tm ORDER BY used LIMIT ?)", (max(1, n - keep),))
        self.db.commit()
        self.db.execute("VACUUM")

    def count(self) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM tm WHERE model=?", (self.model,)).fetchone()[0]

    def close(self):
        with self.lock:
            self.db.commit()
            self.db.close()
