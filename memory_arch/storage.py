from collections import deque
from dataclasses import dataclass, field
import json
import sqlite3
from typing import Any


@dataclass
class Episode:
    id: int
    content: str
    timestamp: float
    last_accessed: float
    access_count: int
    strength: float
    salience: float
    explicitness: float
    importance: float
    status: str
    promoted: bool
    consolidated_into: int | None
    entities: list[str] = field(default_factory=list)
    embedding: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SemanticRelation:
    src: str
    rel: str
    dst: str
    weight: float
    confidence: float
    source_episode_id: int | None
    updated_at: float


class HotCache:
    def __init__(self, capacity: int = 8) -> None:
        self.capacity = max(1, capacity)
        self._items: deque[Episode] = deque(maxlen=self.capacity)

    def push(self, episode: Episode) -> None:
        self._items = deque(
            (e for e in self._items if e.id != episode.id),
            maxlen=self.capacity,
        )
        self._items.append(episode)

    def update(self, episode: Episode) -> None:
        for idx, existing in enumerate(self._items):
            if existing.id == episode.id:
                self._items[idx] = episode
                return

    def remove_ids(self, ids: set[int]) -> None:
        if not ids:
            return
        self._items = deque(
            (e for e in self._items if e.id not in ids),
            maxlen=self.capacity,
        )

    def items(self) -> list[Episode]:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)


class SQLiteStore:
    def __init__(self, db_path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;

            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                timestamp REAL NOT NULL,
                last_accessed REAL NOT NULL,
                access_count INTEGER NOT NULL DEFAULT 1,
                strength REAL NOT NULL DEFAULT 1.0,
                salience REAL NOT NULL DEFAULT 0.5,
                explicitness REAL NOT NULL DEFAULT 0.5,
                importance REAL NOT NULL DEFAULT 0.5,
                status TEXT NOT NULL DEFAULT 'active',
                promoted INTEGER NOT NULL DEFAULT 0,
                consolidated_into INTEGER,
                entities_json TEXT NOT NULL DEFAULT '[]',
                embedding_json TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE INDEX IF NOT EXISTS idx_episodes_status ON episodes(status);
            CREATE INDEX IF NOT EXISTS idx_episodes_timestamp ON episodes(timestamp);

            CREATE TABLE IF NOT EXISTS entities (
                name TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                mention_count INTEGER NOT NULL DEFAULT 1,
                importance REAL NOT NULL DEFAULT 0.5,
                last_seen REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS relations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                src TEXT NOT NULL,
                rel TEXT NOT NULL,
                dst TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                confidence REAL NOT NULL DEFAULT 0.5,
                source_episode_id INTEGER,
                updated_at REAL NOT NULL,
                UNIQUE(src, rel, dst)
            );

            CREATE INDEX IF NOT EXISTS idx_relations_src ON relations(src);
            CREATE INDEX IF NOT EXISTS idx_relations_dst ON relations(dst);

            CREATE TABLE IF NOT EXISTS episode_entities (
                episode_id INTEGER NOT NULL,
                entity_name TEXT NOT NULL,
                PRIMARY KEY (episode_id, entity_name)
            );

            CREATE INDEX IF NOT EXISTS idx_ep_ent_name ON episode_entities(entity_name);
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def _row_to_episode(self, row: sqlite3.Row) -> Episode:
        emb = json.loads(row["embedding_json"]) if row["embedding_json"] else None
        return Episode(
            id=int(row["id"]),
            content=str(row["content"]),
            timestamp=float(row["timestamp"]),
            last_accessed=float(row["last_accessed"]),
            access_count=int(row["access_count"]),
            strength=float(row["strength"]),
            salience=float(row["salience"]),
            explicitness=float(row["explicitness"]),
            importance=float(row["importance"]),
            status=str(row["status"]),
            promoted=bool(row["promoted"]),
            consolidated_into=int(row["consolidated_into"]) if row["consolidated_into"] is not None else None,
            entities=list(json.loads(row["entities_json"])),
            embedding=emb,
            metadata=dict(json.loads(row["metadata_json"])),
        )

    def insert_episode(
        self,
        content: str,
        timestamp: float,
        salience: float,
        explicitness: float,
        importance: float,
        entities: list[str],
        strength: float = 1.0,
        embedding: list[float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Episode:
        cur = self.conn.cursor()
        emb_json = json.dumps(embedding) if embedding is not None else None
        ent_json = json.dumps(entities)
        meta_json = json.dumps(metadata or {})
        cur.execute(
            """
            INSERT INTO episodes (
                content, timestamp, last_accessed, access_count, strength,
                salience, explicitness, importance, status, promoted,
                consolidated_into, entities_json, embedding_json, metadata_json
            ) VALUES (?, ?, ?, 1, ?, ?, ?, ?, 'active', 0, NULL, ?, ?, ?)
            """,
            (
                content, timestamp, timestamp, strength,
                salience, explicitness, importance,
                ent_json, emb_json, meta_json,
            ),
        )
        ep_id = int(cur.lastrowid)
        for ent in entities:
            cur.execute(
                "INSERT OR IGNORE INTO episode_entities (episode_id, entity_name) VALUES (?, ?)",
                (ep_id, ent),
            )
        self.conn.commit()
        return self.get_episode(ep_id)  # type: ignore[return-value]

    def get_episode(self, episode_id: int) -> Episode | None:
        row = self.conn.execute("SELECT * FROM episodes WHERE id = ?", (episode_id,)).fetchone()
        return self._row_to_episode(row) if row is not None else None

    def list_episodes(self, status: str | None = "active") -> list[Episode]:
        if status is None:
            rows = self.conn.execute("SELECT * FROM episodes ORDER BY timestamp ASC, id ASC").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM episodes WHERE status = ? ORDER BY timestamp ASC, id ASC",
                (status,),
            ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def count_episodes(self, status: str | None = "active") -> int:
        if status is None:
            row = self.conn.execute("SELECT COUNT(*) AS c FROM episodes").fetchone()
        else:
            row = self.conn.execute("SELECT COUNT(*) AS c FROM episodes WHERE status = ?", (status,)).fetchone()
        return int(row["c"]) if row is not None else 0

    def update_episode_fields(
        self,
        episode_id: int,
        *,
        strength: float | None = None,
        last_accessed: float | None = None,
        access_count: int | None = None,
        importance: float | None = None,
        salience: float | None = None,
        explicitness: float | None = None,
        status: str | None = None,
        promoted: bool | None = None,
        consolidated_into: int | None = None,
        entities: list[str] | None = None,
        commit: bool = True,
    ) -> None:
        clauses: list[str] = []
        values: list[Any] = []
        if strength is not None:
            clauses.append("strength = ?")
            values.append(float(strength))
        if last_accessed is not None:
            clauses.append("last_accessed = ?")
            values.append(float(last_accessed))
        if access_count is not None:
            clauses.append("access_count = ?")
            values.append(int(access_count))
        if importance is not None:
            clauses.append("importance = ?")
            values.append(float(importance))
        if salience is not None:
            clauses.append("salience = ?")
            values.append(float(salience))
        if explicitness is not None:
            clauses.append("explicitness = ?")
            values.append(float(explicitness))
        if status is not None:
            clauses.append("status = ?")
            values.append(status)
        if promoted is not None:
            clauses.append("promoted = ?")
            values.append(1 if promoted else 0)
        if consolidated_into is not None:
            clauses.append("consolidated_into = ?")
            values.append(int(consolidated_into))
        if entities is not None:
            clauses.append("entities_json = ?")
            values.append(json.dumps(entities))
        if not clauses:
            return
        values.append(episode_id)
        self.conn.execute(
            f"UPDATE episodes SET {', '.join(clauses)} WHERE id = ?",
            values,
        )
        if entities is not None:
            for ent in entities:
                self.conn.execute(
                    "INSERT OR IGNORE INTO episode_entities (episode_id, entity_name) VALUES (?, ?)",
                    (episode_id, ent),
                )
        if commit:
            self.conn.commit()

    def upsert_entity(self, name: str, kind: str, timestamp: float, importance: float = 0.5, commit: bool = False) -> None:
        self.conn.execute(
            """
            INSERT INTO entities (name, kind, mention_count, importance, last_seen)
            VALUES (?, ?, 1, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                mention_count = mention_count + 1,
                importance = MAX(importance, excluded.importance),
                last_seen = MAX(last_seen, excluded.last_seen)
            """,
            (name, kind, importance, timestamp),
        )
        if commit:
            self.conn.commit()

    def upsert_relation(
        self,
        src: str,
        rel: str,
        dst: str,
        weight: float,
        confidence: float,
        source_episode_id: int | None,
        timestamp: float,
        commit: bool = False,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO relations (src, rel, dst, weight, confidence, source_episode_id, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(src, rel, dst) DO UPDATE SET
                weight = weight + excluded.weight,
                confidence = MAX(confidence, excluded.confidence),
                source_episode_id = COALESCE(excluded.source_episode_id, source_episode_id),
                updated_at = MAX(updated_at, excluded.updated_at)
            """,
            (src, rel, dst, weight, confidence, source_episode_id, timestamp),
        )
        if commit:
            self.conn.commit()

    def commit(self) -> None:
        self.conn.commit()

    def entity_degrees(self) -> dict[str, int]:
        degrees: dict[str, int] = {}
        rows = self.conn.execute(
            """
            SELECT node, COUNT(*) AS deg FROM (
                SELECT src AS node FROM relations
                UNION ALL
                SELECT dst AS node FROM relations
            )
            GROUP BY node
            """
        ).fetchall()
        for r in rows:
            degrees[str(r["node"])] = int(r["deg"])

        ep_rows = self.conn.execute(
            "SELECT entity_name, COUNT(*) AS c FROM episode_entities GROUP BY entity_name"
        ).fetchall()
        for r in ep_rows:
            name = str(r["entity_name"])
            degrees[name] = degrees.get(name, 0) + int(r["c"])
        return degrees

    def graph_neighbors(self, seeds: list[str], hops: int = 2) -> dict[str, float]:
        if not seeds:
            return {}
        degrees = self.entity_degrees()
        scores: dict[str, float] = {s: 1.0 for s in seeds}
        frontier = list(seeds)
        for hop in range(hops):
            decay = 0.55 ** (hop + 1)
            next_frontier: list[str] = []
            for node in frontier:
                # Attenuate traversal across high-degree hub nodes (e.g. shared components).
                hub_damp = 1.0 / max(1.0, (degrees.get(node, 1) ** 0.5))
                rows = self.conn.execute(
                    "SELECT src, dst, confidence FROM relations WHERE src = ? OR dst = ?",
                    (node, node),
                ).fetchall()
                for r in rows:
                    neighbor = str(r["dst"]) if str(r["src"]) == node else str(r["src"])
                    cand = scores[node] * decay * hub_damp * (0.5 + 0.5 * float(r["confidence"]))
                    if cand > scores.get(neighbor, 0.0) and cand >= 0.04:
                        scores[neighbor] = cand
                        next_frontier.append(neighbor)
            frontier = next_frontier
            if not frontier:
                break
        return scores

    def episodes_for_entities(self, entity_names: list[str], status: str = "active") -> dict[int, set[str]]:
        if not entity_names:
            return {}
        placeholders = ",".join("?" for _ in entity_names)
        rows = self.conn.execute(
            f"""
            SELECT ee.episode_id, ee.entity_name
            FROM episode_entities ee
            JOIN episodes e ON e.id = ee.episode_id
            WHERE e.status = ? AND ee.entity_name IN ({placeholders})
            """,
            [status, *entity_names],
        ).fetchall()
        out: dict[int, set[str]] = {}
        for r in rows:
            eid = int(r["episode_id"])
            out.setdefault(eid, set()).add(str(r["entity_name"]))
        return out

    def relations_for_entities(self, entity_names: list[str], limit: int = 200) -> list[SemanticRelation]:
        if not entity_names:
            return []
        placeholders = ",".join("?" for _ in entity_names)
        rows = self.conn.execute(
            f"""
            SELECT * FROM relations
            WHERE src IN ({placeholders}) OR dst IN ({placeholders})
            ORDER BY
                CASE WHEN src IN ({placeholders}) THEN 0 ELSE 1 END,
                confidence DESC,
                weight DESC,
                updated_at DESC
            LIMIT ?
            """,
            [*entity_names, *entity_names, *entity_names, limit],
        ).fetchall()
        return [
            SemanticRelation(
                src=str(r["src"]),
                rel=str(r["rel"]),
                dst=str(r["dst"]),
                weight=float(r["weight"]),
                confidence=float(r["confidence"]),
                source_episode_id=int(r["source_episode_id"]) if r["source_episode_id"] is not None else None,
                updated_at=float(r["updated_at"]),
            )
            for r in rows
        ]

    def graph_stats(self) -> tuple[int, int]:
        e_row = self.conn.execute("SELECT COUNT(*) AS c FROM entities").fetchone()
        r_row = self.conn.execute("SELECT COUNT(*) AS c FROM relations").fetchone()
        return (int(e_row["c"]), int(r_row["c"]))
