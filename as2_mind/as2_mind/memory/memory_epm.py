"""VENOM Evidence-Preserving Memory (EPM) backed by a single SQLite WAL database.

Implements Pillar 3 + Document 2 Ch. 7 exact schema:
  1. episodic_events  — folded event intervals + HORMA raw trace/image pointers
  2. person_memory    — confidence-first identity rule (guesses NEVER overwrite verified IDs)
  3. object_memory    — STRICT separation of visual_* sightings vs verbal_* assertions
                        + Commit-Before-Replace + Worth-Remembering surprise gating
  4. semantic_facts   — durable user preferences, taboos, room priors
  5. basket_inventory — ActionExecutor single-writer rear basket ledger + wrist visual check ts
  6. route_memory     — REA O(1) historical task-skill success rate & latency table
  7. playbooks        — Stage-1 Active Dreaming practical lessons & verified params
  8. skill_registry   — Stage-2/3 promoted Tier-2 code skills registry
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS episodic_events (
    event_id        TEXT PRIMARY KEY,
    mission_id      TEXT,
    started_at      REAL NOT NULL,
    ended_at        REAL NOT NULL,
    floor_id        TEXT DEFAULT 'unknown',
    robot_x         REAL,
    robot_y         REAL,
    intent          TEXT NOT NULL,
    tier_used       TEXT NOT NULL,
    status          TEXT NOT NULL,
    failure_code    TEXT,
    summary         TEXT NOT NULL,
    key_image_path  TEXT DEFAULT '',
    raw_trace_path  TEXT DEFAULT '',
    consolidated    INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS person_memory (
    person_id       TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    appearance      TEXT DEFAULT '',
    confidence      REAL NOT NULL DEFAULT 0.5,
    verified        INTEGER NOT NULL DEFAULT 0,
    last_floor      TEXT DEFAULT 'unknown',
    last_x          REAL,
    last_y          REAL,
    last_seen_ts    REAL,
    notes           TEXT DEFAULT '',
    metadata_json   TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS object_memory (
    obj_id              TEXT PRIMARY KEY,
    name                TEXT NOT NULL,
    category            TEXT DEFAULT '',
    owner_person_id     TEXT DEFAULT '',
    visual_floor        TEXT DEFAULT 'unknown',
    visual_room         TEXT DEFAULT '',
    visual_x            REAL,
    visual_y            REAL,
    visual_z            REAL,
    visual_confidence   REAL DEFAULT 0.0,
    last_visual_ts      REAL,
    visual_image_path   TEXT DEFAULT '',
    verbal_floor        TEXT DEFAULT '',
    verbal_room         TEXT DEFAULT '',
    verbal_note         TEXT DEFAULT '',
    verbal_speaker      TEXT DEFAULT '',
    verbal_claims_json  TEXT DEFAULT '[]',
    last_verbal_ts      REAL,
    updated_at          REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_obj_name ON object_memory(name);
CREATE INDEX IF NOT EXISTS idx_obj_vfloor ON object_memory(visual_floor);

CREATE TABLE IF NOT EXISTS semantic_facts (
    fact_id         TEXT PRIMARY KEY,
    scope           TEXT NOT NULL,
    subject         TEXT NOT NULL,
    content         TEXT NOT NULL,
    source          TEXT NOT NULL,
    confidence      REAL NOT NULL DEFAULT 1.0,
    updated_at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS basket_inventory (
    item_name           TEXT PRIMARY KEY,
    quantity            INTEGER NOT NULL DEFAULT 1,
    note                TEXT DEFAULT '',
    last_executor_ts    REAL NOT NULL,
    last_wrist_check_ts REAL
);

CREATE TABLE IF NOT EXISTS route_memory (
    task_pattern    TEXT NOT NULL,
    skill_name      TEXT NOT NULL,
    tier            TEXT NOT NULL,
    success_count   INTEGER NOT NULL DEFAULT 0,
    fail_count      INTEGER NOT NULL DEFAULT 0,
    avg_elapsed_s   REAL NOT NULL DEFAULT 0.0,
    last_used_ts    REAL NOT NULL,
    PRIMARY KEY (task_pattern, skill_name)
);

CREATE TABLE IF NOT EXISTS playbooks (
    playbook_id     TEXT PRIMARY KEY,
    scope_room      TEXT DEFAULT '*',
    scope_object    TEXT DEFAULT '*',
    scope_skill     TEXT DEFAULT '*',
    lesson          TEXT NOT NULL,
    verified_params TEXT DEFAULT '{}',
    support_count   INTEGER NOT NULL DEFAULT 1,
    updated_at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS skill_registry (
    skill_name      TEXT PRIMARY KEY,
    version         TEXT NOT NULL,
    stage           TEXT NOT NULL,
    file_path       TEXT NOT NULL,
    code_sha256     TEXT NOT NULL,
    pass_count      INTEGER NOT NULL DEFAULT 0,
    fail_count      INTEGER NOT NULL DEFAULT 0,
    approved_by     TEXT DEFAULT '',
    updated_at      REAL NOT NULL
);
"""


OBJECT_ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "blue_cup": (
        "blue_cup", "blue cup", "bluecup",
        "蓝杯子", "蓝色杯子", "蓝色的杯子", "蓝杯", "蓝水杯", "蓝色水杯",
    ),
    "red_hot_cup": (
        "red_hot_cup", "red hot cup", "red_cup", "red cup",
        "红杯子", "红色杯子", "红色的杯子", "红色热杯子", "红热杯子",
        "热杯子", "烫杯子", "红杯", "红水杯", "红色水杯", "烫杯",
    ),
    "green_bottle": (
        "green_bottle", "green bottle", "greenbottle",
        "绿瓶子", "绿色瓶子", "绿色的瓶子", "绿瓶", "绿色水瓶", "绿水瓶",
    ),
    "yellow_banana": (
        "yellow_banana", "yellow banana", "banana",
        "香蕉", "黄香蕉", "黄色香蕉", "一根香蕉",
    ),
    "medicine_box": (
        "medicine_box", "medicine box",
        "药盒", "白色药盒", "医药盒",
    ),
    "soup_can": (
        "soup_can", "soup can", "tomato_soup_can",
        "罐头", "汤罐", "汤罐头", "番茄汤罐头",
    ),
    "f5_medicine_bottle": (
        "f5_medicine_bottle", "medicine_bottle",
        "五楼药瓶", "药瓶", "橙色药瓶", "橘色药瓶", "橙色瓶子",
    ),
    "f5_glasses_box": (
        "f5_glasses_box", "glasses_box",
        "五楼眼镜盒", "眼镜盒",
    ),
    "f5_banana": (
        "f5_banana",
        "五楼香蕉",
    ),
}

_EXACT_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canon, _aliases in OBJECT_ALIAS_GROUPS.items():
    for _a in _aliases:
        _EXACT_ALIAS_TO_CANONICAL[_a.lower()] = _canon

_ALL_CANONICALS_BY_LEN = sorted(OBJECT_ALIAS_GROUPS.keys(), key=len, reverse=True)
_ALL_ALIASES_BY_LEN = sorted(
    ((_a.lower(), _c) for _c, _als in OBJECT_ALIAS_GROUPS.items() for _a in _als),
    key=lambda kv: len(kv[0]),
    reverse=True,
)


def _canonicalize_object_name(name: str, floor_id: str | None = None) -> str:
    raw = str(name or "").strip()
    if not raw:
        return ""
    low = raw.lower()
    # Floor-specific disambiguation for generic banana
    if floor_id == "floor5" and low in ("banana", "香蕉", "黄香蕉", "黄色香蕉"):
        return "f5_banana"
    if low in _EXACT_ALIAS_TO_CANONICAL:
        return _EXACT_ALIAS_TO_CANONICAL[low]
    # Composite names like "green_bottle 绿色瓶子" or "red_hot_cup 红杯子(热水, 禁忌)"
    for canon in _ALL_CANONICALS_BY_LEN:
        if canon in low:
            return canon
    for alias, canon in _ALL_ALIASES_BY_LEN:
        if len(alias) >= 2 and alias in low:
            if floor_id == "floor5" and canon == "yellow_banana":
                return "f5_banana"
            return canon
    return raw


def _matching_canonicals_for_query(query: str) -> list[str]:
    q = str(query or "").strip().lower()
    if not q:
        return []
    if q in _EXACT_ALIAS_TO_CANONICAL:
        c = _EXACT_ALIAS_TO_CANONICAL[q]
        if q in ("banana", "香蕉"):
            return ["yellow_banana", "f5_banana"]
        return [c]
    hits: list[str] = []
    for canon, aliases in OBJECT_ALIAS_GROUPS.items():
        if q == canon or q in canon:
            hits.append(canon)
            continue
        for a in aliases:
            al = a.lower()
            if al in q or (len(q) >= 2 and q in al):
                hits.append(canon)
                break
    return hits


def _parse_claims_json(raw: Any, row: sqlite3.Row | dict[str, Any] | None = None) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                claims = [c for c in parsed if isinstance(c, dict)]
        except Exception:
            claims = []
    elif isinstance(raw, list):
        claims = [c for c in raw if isinstance(c, dict)]
    if not claims and row is not None:
        # Backward compatibility for pre-migration rows that only have scalar verbal_* fields
        last_vts = row["last_verbal_ts"] if "last_verbal_ts" in row.keys() else None
        note = row["verbal_note"] if "verbal_note" in row.keys() else ""
        spk = row["verbal_speaker"] if "verbal_speaker" in row.keys() else ""
        if last_vts is not None or note or spk:
            claims = [{
                "speaker": str(spk or "user"),
                "note": str(note or ""),
                "floor_hint": str(row["verbal_floor"] if "verbal_floor" in row.keys() else ""),
                "room_hint": str(row["verbal_room"] if "verbal_room" in row.keys() else ""),
                "ts": last_vts,
            }]
    return claims


class MemoryEPM:
    """Single-file SQLite WAL Evidence-Preserving Memory store."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(object_memory)").fetchall()
            }
            if "verbal_claims_json" not in cols:
                self._conn.execute(
                    "ALTER TABLE object_memory ADD COLUMN verbal_claims_json TEXT DEFAULT '[]'"
                )
            p_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(person_memory)").fetchall()
            }
            if "metadata_json" not in p_cols:
                self._conn.execute(
                    "ALTER TABLE person_memory ADD COLUMN metadata_json TEXT DEFAULT '{}'"
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------- 1. Episodic Memory ----------
    def record_episode(
        self,
        event_id: str,
        intent: str,
        tier_used: str,
        status: str,
        summary: str,
        started_at: float,
        ended_at: float,
        floor_id: str = "unknown",
        robot_x: float | None = None,
        robot_y: float | None = None,
        mission_id: str | None = None,
        failure_code: str | None = None,
        key_image_path: str = "",
        raw_trace_path: str = "",
    ) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO episodic_events
                   (event_id, mission_id, started_at, ended_at, floor_id, robot_x, robot_y,
                    intent, tier_used, status, failure_code, summary, key_image_path, raw_trace_path, consolidated)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)""",
                (
                    event_id, mission_id, started_at, ended_at, floor_id, robot_x, robot_y,
                    intent, tier_used, status, failure_code, summary, key_image_path, raw_trace_path,
                ),
            )
            self._conn.commit()

    def update_episode_status(
        self,
        event_id: str,
        status: str,
        failure_code: str | None = None,
        summary_suffix: str = "",
    ) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "SELECT summary FROM episodic_events WHERE event_id = ?", (event_id,)
            ).fetchone()
            if cur is None:
                return False
            summary = str(cur["summary"] or "")
            suffix = str(summary_suffix or "").strip()
            if suffix and suffix not in summary:
                summary = f"{summary} | {suffix}" if summary else suffix
            self._conn.execute(
                "UPDATE episodic_events SET status = ?, failure_code = ?, summary = ? WHERE event_id = ?",
                (status, failure_code, summary, event_id),
            )
            self._conn.commit()
            return True

    def recent_episodes(self, limit: int = 8) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM episodic_events ORDER BY ended_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # ---------- 2. Person Memory (Confidence-First + VENOM Owner Appearance) ----------
    @staticmethod
    def _parse_person_meta(raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            return dict(raw)
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
        return {}

    def upsert_person(
        self,
        person_id: str,
        name: str,
        appearance: str = "",
        confidence: float = 0.6,
        verified: bool = False,
        floor_id: str = "unknown",
        x: float | None = None,
        y: float | None = None,
        notes: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            cur = self._conn.execute("SELECT * FROM person_memory WHERE person_id = ?", (person_id,)).fetchone()
            if cur is not None:
                # VENOM confidence-first rule: unverified guess NEVER overwrites verified identity
                if cur["verified"] and not verified:
                    # Only update spatial last-seen location if provided, keep verified identity intact
                    self._conn.execute(
                        "UPDATE person_memory SET last_floor=?, last_x=?, last_y=?, last_seen_ts=? WHERE person_id=?",
                        (
                            floor_id or cur["last_floor"],
                            x if x is not None else cur["last_x"],
                            y if y is not None else cur["last_y"],
                            now,
                            person_id,
                        ),
                    )
                    self._conn.commit()
                    return {"status": "preserved_verified_identity", "person_id": person_id}
                new_verified = 1 if (cur["verified"] or verified) else 0
                new_conf = max(float(cur["confidence"]), confidence) if new_verified else confidence
                cur_meta = self._parse_person_meta(cur["metadata_json"] if "metadata_json" in cur.keys() else "{}")
                if metadata:
                    for mk, mv in metadata.items():
                        if mv is not None and mv != "" and mv != []:
                            cur_meta[mk] = mv
                meta_json = json.dumps(cur_meta, ensure_ascii=False)
                self._conn.execute(
                    """UPDATE person_memory SET name=?, appearance=?, confidence=?, verified=?,
                       last_floor=?, last_x=?, last_y=?, last_seen_ts=?, notes=?, metadata_json=? WHERE person_id=?""",
                    (
                        name or cur["name"],
                        appearance or cur["appearance"],
                        new_conf,
                        new_verified,
                        floor_id or cur["last_floor"],
                        x if x is not None else cur["last_x"],
                        y if y is not None else cur["last_y"],
                        now,
                        notes or cur["notes"],
                        meta_json,
                        person_id,
                    ),
                )
            else:
                meta_json = json.dumps(metadata or {}, ensure_ascii=False)
                self._conn.execute(
                    """INSERT INTO person_memory
                       (person_id, name, appearance, confidence, verified, last_floor, last_x, last_y, last_seen_ts, notes, metadata_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        person_id,
                        name,
                        appearance,
                        confidence,
                        1 if verified else 0,
                        floor_id,
                        x,
                        y,
                        now,
                        notes,
                        meta_json,
                    ),
                )
            self._conn.commit()
            return {"status": "updated", "person_id": person_id}

    def upsert_owner_appearance(
        self,
        *,
        person_id: str = "owner",
        name: str = "主人",
        appearance: str = "",
        upper_color: str = "",
        lower_color: str = "",
        clothing_type: str = "",
        accessories: list[str] | tuple[str, ...] | None = None,
        hsv_sig: list[float] | tuple[float, ...] | None = None,
        track_id: int | None = None,
        confidence: float = 0.85,
        verified: bool = False,
        floor_id: str = "unknown",
        x: float | None = None,
        y: float | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Record or update VENOM owner appearance cues honoring confidence-first identity rules."""
        acc_list = [str(a).strip() for a in (accessories or ()) if str(a).strip()]
        desc_parts: list[str] = []
        if appearance.strip():
            desc_parts.append(appearance.strip())
        else:
            if upper_color or clothing_type:
                desc_parts.append(f"上衣:{upper_color}{clothing_type}".strip())
            if lower_color:
                desc_parts.append(f"下装:{lower_color}")
            if acc_list:
                desc_parts.append("配饰:" + "/".join(acc_list))
        app_text = "，".join(desc_parts)

        with self._lock:
            cur = self._conn.execute("SELECT * FROM person_memory WHERE person_id = ?", (person_id,)).fetchone()
            cur_meta = self._parse_person_meta(cur["metadata_json"] if cur is not None and "metadata_json" in cur.keys() else "{}")
            tid_hist = [int(t) for t in cur_meta.get("track_id_history", []) if isinstance(t, (int, float))]
            if track_id is not None:
                tid_i = int(track_id)
                if tid_i not in tid_hist:
                    tid_hist.append(tid_i)
                tid_hist = tid_hist[-20:]

            new_meta: dict[str, Any] = dict(cur_meta)
            colors_dict = dict(cur_meta.get("clothing_colors") or {})
            if upper_color:
                colors_dict["upper"] = upper_color
            if lower_color:
                colors_dict["lower"] = lower_color
            if colors_dict:
                new_meta["clothing_colors"] = colors_dict
            if clothing_type:
                new_meta["clothing_type"] = clothing_type
            if acc_list:
                new_meta["accessories"] = acc_list
            if hsv_sig is not None and len(hsv_sig) == 16:
                new_meta["hsv_sig"] = [round(float(v), 5) for v in hsv_sig]
            if tid_hist:
                new_meta["track_id_history"] = tid_hist

            return self.upsert_person(
                person_id=person_id,
                name=name,
                appearance=app_text,
                confidence=confidence,
                verified=verified,
                floor_id=floor_id,
                x=x,
                y=y,
                notes=notes or "owner",
                metadata=new_meta,
            )

    def get_owner_appearance(self, person_id: str = "owner") -> dict[str, Any] | None:
        """Fetch stored owner appearance record & parsed VENOM metadata."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM person_memory WHERE person_id = ?", (person_id,)).fetchone()
            if row is None:
                row = self._conn.execute(
                    """SELECT * FROM person_memory
                       WHERE lower(person_id) LIKE '%owner%'
                          OR lower(notes) LIKE '%owner%'
                          OR notes LIKE '%主人%'
                          OR verified = 1
                       ORDER BY verified DESC, confidence DESC, last_seen_ts DESC
                       LIMIT 1"""
                ).fetchone()
            if row is None:
                return None
            out = dict(row)
            out["metadata"] = self._parse_person_meta(out.get("metadata_json"))
            return out

    def score_candidate_appearance(
        self,
        cand_hsv_sig: list[float] | tuple[float, ...] | None,
        track_id: int | None = None,
        person_id: str = "owner",
    ) -> float:
        """Compare candidate 16-float HSV signature & track history against stored VENOM owner cues."""
        owner = self.get_owner_appearance(person_id=person_id)
        if not owner:
            return 0.5
        meta = owner.get("metadata") or {}
        stored_sig = meta.get("hsv_sig")
        tid_hist = set(int(t) for t in meta.get("track_id_history", []) if isinstance(t, (int, float)))
        tid_bonus = 0.08 if (track_id is not None and int(track_id) in tid_hist) else 0.0

        if not cand_hsv_sig or len(cand_hsv_sig) != 16 or not stored_sig or len(stored_sig) != 16:
            return min(1.0, 0.5 + tid_bonus)

        bc_u = sum(math.sqrt(max(0.0, float(a) * float(b))) for a, b in zip(stored_sig[:8], cand_hsv_sig[:8]))
        bc_l = sum(math.sqrt(max(0.0, float(a) * float(b))) for a, b in zip(stored_sig[8:16], cand_hsv_sig[8:16]))
        d_u = math.sqrt(max(0.0, 1.0 - min(1.0, bc_u)))
        d_l = math.sqrt(max(0.0, 1.0 - min(1.0, bc_l)))
        sim = math.exp(-2.4 * (0.65 * d_u + 0.35 * d_l))
        return round(min(1.0, max(0.0, sim + tid_bonus)), 4)

    def query_persons(self, query: str = "") -> list[dict[str, Any]]:
        with self._lock:
            if query:
                rows = self._conn.execute(
                    "SELECT * FROM person_memory WHERE name LIKE ? OR notes LIKE ? OR appearance LIKE ? ORDER BY last_seen_ts DESC",
                    (f"%{query}%", f"%{query}%", f"%{query}%"),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM person_memory ORDER BY last_seen_ts DESC LIMIT 10").fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["metadata"] = self._parse_person_meta(d.get("metadata_json"))
            out.append(d)
        return out

    # ---------- 3. Object Memory (Visual Truth vs Verbal Assertion STRICT Separation) ----------
    def _find_object_row(self, raw_name: str, floor_id: str | None = None) -> tuple[sqlite3.Row | None, str]:
        """Resolve an object row across canonical aliases to prevent fragmented duplicate rows."""
        raw_clean = raw_name.strip()
        canon = _canonicalize_object_name(raw_clean, floor_id=floor_id)
        candidates: list[str] = [raw_clean.lower(), canon.lower()]
        if canon in OBJECT_ALIAS_GROUPS:
            candidates.extend(a.lower() for a in OBJECT_ALIAS_GROUPS[canon])
        uniq = list(dict.fromkeys(c for c in candidates if c))
        if not uniq:
            return None, canon
        placeholders = ",".join("?" for _ in uniq)
        cur = self._conn.execute(
            f"""SELECT * FROM object_memory
                WHERE lower(name) IN ({placeholders})
                ORDER BY (last_visual_ts IS NOT NULL) DESC, updated_at DESC
                LIMIT 1""",
            uniq,
        ).fetchone()
        return cur, canon

    def record_visual_object(
        self,
        name: str,
        floor_id: str,
        x: float,
        y: float,
        z: float = 0.5,
        room: str = "",
        confidence: float = 0.85,
        image_path: str = "",
        category: str = "",
        owner_person_id: str = "",
        surprise_dist_m: float = 0.35,
        surprise_age_s: float = 600.0,
        force: bool = False,
    ) -> dict[str, Any]:
        """Commit visual sighting ONLY when confidence passes threshold (Commit-Before-Replace) & surprise gate."""
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(confidence)):
            raise ValueError("x, y, z, and confidence must be finite numbers")
        if confidence < 0.45 and not force:
            return {"status": "rejected_low_confidence", "name": name, "confidence": confidence}

        now = time.time()
        with self._lock:
            cur, canon_name = self._find_object_row(name, floor_id=floor_id)
            stored_name = canon_name or name.strip()
            if cur is not None:
                # Worth Remembering surprise gating (bypassed if a newer verbal claim intervened)
                same_floor = (cur["visual_floor"] == floor_id)
                moved_m = 999.0
                if cur["visual_x"] is not None and cur["visual_y"] is not None:
                    moved_m = math.hypot(x - float(cur["visual_x"]), y - float(cur["visual_y"]))
                last_v_ts = float(cur["last_visual_ts"]) if cur["last_visual_ts"] is not None else None
                last_c_ts = float(cur["last_verbal_ts"]) if cur["last_verbal_ts"] is not None else None
                verbal_intervened = last_c_ts is not None and (last_v_ts is None or last_c_ts > last_v_ts)
                age_s = now - float(last_v_ts or 0.0)
                if not force and not verbal_intervened and same_floor and moved_m < surprise_dist_m and age_s < surprise_age_s:
                    return {"status": "skipped_unsurprising", "obj_id": cur["obj_id"], "moved_m": round(moved_m, 3)}
                self._conn.execute(
                    """UPDATE object_memory SET
                       name=?,
                       category=COALESCE(NULLIF(?, ''), category),
                       owner_person_id=COALESCE(NULLIF(?, ''), owner_person_id),
                       visual_floor=?, visual_room=?, visual_x=?, visual_y=?, visual_z=?,
                       visual_confidence=?, last_visual_ts=?, visual_image_path=?, updated_at=?
                       WHERE obj_id=?""",
                    (
                        stored_name, category, owner_person_id, floor_id, room or cur["visual_room"],
                        x, y, z, confidence, now, image_path or cur["visual_image_path"], now, cur["obj_id"],
                    ),
                )
                self._conn.commit()
                return {"status": "visual_committed", "obj_id": cur["obj_id"], "name": stored_name}
            else:
                obj_id = f"obj_{uuid.uuid4().hex[:8]}"
                self._conn.execute(
                    """INSERT INTO object_memory
                       (obj_id, name, category, owner_person_id,
                        visual_floor, visual_room, visual_x, visual_y, visual_z,
                        visual_confidence, last_visual_ts, visual_image_path, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        obj_id, stored_name, category, owner_person_id,
                        floor_id, room, x, y, z, confidence, now, image_path, now,
                    ),
                )
                self._conn.commit()
                return {"status": "visual_created", "obj_id": obj_id, "name": stored_name}

    def record_verbal_object_claim(
        self,
        name: str,
        note: str,
        speaker: str = "user",
        floor_hint: str = "",
        room_hint: str = "",
    ) -> dict[str, Any]:
        """VENOM rule: verbal claims ONLY update verbal_* fields and NEVER touch visual_* truth!"""
        now = time.time()
        spk_clean = str(speaker or "user").strip() or "user"
        note_clean = str(note or "").strip()
        floor_clean = str(floor_hint or "").strip()
        room_clean = str(room_hint or "").strip()
        new_claim = {
            "speaker": spk_clean,
            "note": note_clean,
            "floor_hint": floor_clean,
            "room_hint": room_clean,
            "ts": now,
        }
        with self._lock:
            cur, canon_name = self._find_object_row(name, floor_id=floor_clean or None)
            stored_name = canon_name or name.strip()
            if cur is not None:
                claims = _parse_claims_json(
                    cur["verbal_claims_json"] if "verbal_claims_json" in cur.keys() else "[]",
                    row=cur,
                )
                claims.append(new_claim)
                if len(claims) > 30:
                    claims = claims[-30:]
                claims_json = json.dumps(claims, ensure_ascii=False)
                speakers_ordered = list(dict.fromkeys(str(c.get("speaker", "user")) for c in claims if c.get("speaker")))
                if len(claims) == 1:
                    merged_note = note_clean
                    merged_speaker = spk_clean
                else:
                    merged_note = " | ".join(
                        f"[{c.get('speaker', 'user')}] {c.get('note', '')}" for c in claims
                    )
                    merged_speaker = ", ".join(speakers_ordered)
                self._conn.execute(
                    """UPDATE object_memory SET
                       verbal_floor=?, verbal_room=?, verbal_note=?, verbal_speaker=?,
                       verbal_claims_json=?, last_verbal_ts=?, updated_at=?
                       WHERE obj_id=?""",
                    (
                        floor_clean, room_clean, merged_note, merged_speaker,
                        claims_json, now, now, cur["obj_id"],
                    ),
                )
                self._conn.commit()
                return {
                    "status": "verbal_recorded_visual_preserved",
                    "obj_id": cur["obj_id"],
                    "name": cur["name"],
                    "visual_floor": cur["visual_floor"],
                    "last_visual_ts": cur["last_visual_ts"],
                    "verbal_claims": claims,
                }
            else:
                obj_id = f"obj_{uuid.uuid4().hex[:8]}"
                claims = [new_claim]
                claims_json = json.dumps(claims, ensure_ascii=False)
                self._conn.execute(
                    """INSERT INTO object_memory
                       (obj_id, name, verbal_floor, verbal_room, verbal_note, verbal_speaker,
                        verbal_claims_json, last_verbal_ts, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        obj_id, stored_name, floor_clean, room_clean, note_clean, spk_clean,
                        claims_json, now, now,
                    ),
                )
                self._conn.commit()
                return {
                    "status": "verbal_created",
                    "obj_id": obj_id,
                    "name": stored_name,
                    "verbal_claims": claims,
                }

    def query_objects(
        self,
        name_query: str = "",
        floor_id: str | None = None,
        robot_xy: tuple[float, float] | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM object_memory WHERE 1=1"
        params: list[Any] = []
        if name_query:
            q_raw = name_query.strip()
            terms: list[str] = [q_raw]
            for canon in _matching_canonicals_for_query(q_raw):
                terms.append(canon)
                terms.extend(OBJECT_ALIAS_GROUPS.get(canon, ()))
            uniq_terms = list(dict.fromkeys(t.lower() for t in terms if t))
            clauses = []
            for t in uniq_terms:
                like = f"%{t}%"
                clauses.append(
                    "(lower(name) LIKE ? OR lower(category) LIKE ? OR lower(verbal_note) LIKE ? OR lower(COALESCE(verbal_claims_json,'')) LIKE ?)"
                )
                params.extend([like, like, like, like])
            if clauses:
                sql += " AND (" + " OR ".join(clauses) + ")"
        if floor_id:
            sql += " AND (visual_floor = ? OR verbal_floor = ? OR COALESCE(verbal_claims_json,'') LIKE ?)"
            params.extend([floor_id, floor_id, f'%"{floor_id}"%'])
        with self._lock:
            raw_rows = self._conn.execute(sql, params).fetchall()
        rows: list[dict[str, Any]] = []
        for r in raw_rows:
            d = dict(r)
            d["verbal_claims"] = _parse_claims_json(d.get("verbal_claims_json"), row=r)
            rows.append(d)
        if robot_xy is not None:
            rx, ry = robot_xy
            def sort_key(r: dict[str, Any]) -> tuple[int, float]:
                if r.get("visual_x") is not None and r.get("visual_y") is not None:
                    return (0, math.hypot(float(r["visual_x"]) - rx, float(r["visual_y"]) - ry))
                return (1, 999.0)
            rows.sort(key=sort_key)
        else:
            rows.sort(key=lambda r: float(r.get("updated_at") or 0.0), reverse=True)
        return rows

    # ---------- 4. Semantic Facts ----------
    def upsert_fact(
        self,
        scope: str,
        subject: str,
        content: str,
        source: str = "user_explicit",
        confidence: float = 1.0,
    ) -> str:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "SELECT fact_id FROM semantic_facts WHERE scope=? AND lower(subject)=lower(?) AND content=?",
                (scope, subject, content),
            ).fetchone()
            if cur:
                self._conn.execute(
                    "UPDATE semantic_facts SET confidence=?, updated_at=? WHERE fact_id=?",
                    (confidence, now, cur["fact_id"]),
                )
                self._conn.commit()
                return str(cur["fact_id"])
            fid = f"fact_{uuid.uuid4().hex[:8]}"
            self._conn.execute(
                "INSERT INTO semantic_facts (fact_id, scope, subject, content, source, confidence, updated_at) VALUES (?,?,?,?,?,?,?)",
                (fid, scope, subject, content, source, confidence, now),
            )
            self._conn.commit()
            return fid

    def list_facts(self, scope: str | None = None, limit: int = 15) -> list[dict[str, Any]]:
        with self._lock:
            if scope:
                rows = self._conn.execute(
                    "SELECT * FROM semantic_facts WHERE scope=? ORDER BY updated_at DESC LIMIT ?", (scope, limit)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """SELECT * FROM semantic_facts
                       ORDER BY
                         CASE scope
                           WHEN 'taboo' THEN 0
                           WHEN 'safety_rule' THEN 1
                           WHEN 'room_prior' THEN 2
                           ELSE 3
                         END ASC,
                         updated_at DESC
                       LIMIT ?""",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    # ---------- 5. Basket Inventory (Single-Writer Ledger) ----------
    def set_basket_item(self, item_name: str, quantity: int, note: str = "", wrist_verified: bool = False) -> None:
        now = time.time()
        with self._lock:
            if quantity <= 0:
                self._conn.execute("DELETE FROM basket_inventory WHERE lower(item_name)=lower(?)", (item_name.strip(),))
            else:
                self._conn.execute(
                    """INSERT INTO basket_inventory (item_name, quantity, note, last_executor_ts, last_wrist_check_ts)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT(item_name) DO UPDATE SET
                         quantity=excluded.quantity,
                         note=COALESCE(NULLIF(excluded.note,''), basket_inventory.note),
                         last_executor_ts=excluded.last_executor_ts,
                         last_wrist_check_ts=CASE WHEN ? THEN excluded.last_executor_ts ELSE basket_inventory.last_wrist_check_ts END""",
                    (item_name.strip(), quantity, note, now, now if wrist_verified else None, 1 if wrist_verified else 0),
                )
            self._conn.commit()

    def get_basket(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute("SELECT * FROM basket_inventory ORDER BY last_executor_ts DESC").fetchall()]

    # ---------- 6. REA Route Memory ----------
    def update_route_stats(self, task_pattern: str, skill_name: str, tier: str, succeeded: bool, elapsed_s: float) -> None:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM route_memory WHERE task_pattern=? AND skill_name=?", (task_pattern, skill_name)
            ).fetchone()
            if cur:
                sc = int(cur["success_count"]) + (1 if succeeded else 0)
                fc = int(cur["fail_count"]) + (0 if succeeded else 1)
                total = sc + fc
                avg_t = ((float(cur["avg_elapsed_s"]) * (total - 1)) + elapsed_s) / max(1, total)
                self._conn.execute(
                    "UPDATE route_memory SET tier=?, success_count=?, fail_count=?, avg_elapsed_s=?, last_used_ts=? WHERE task_pattern=? AND skill_name=?",
                    (tier, sc, fc, avg_t, now, task_pattern, skill_name),
                )
            else:
                self._conn.execute(
                    "INSERT INTO route_memory (task_pattern, skill_name, tier, success_count, fail_count, avg_elapsed_s, last_used_ts) VALUES (?,?,?,?,?,?,?)",
                    (task_pattern, skill_name, tier, 1 if succeeded else 0, 0 if succeeded else 1, elapsed_s, now),
                )
            self._conn.commit()

    def best_route(self, task_pattern: str, min_runs: int = 2, min_rate: float = 0.80) -> dict[str, Any] | None:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM route_memory WHERE task_pattern=?", (task_pattern,)
            ).fetchall()
        best = None
        best_score = -1.0
        for r in rows:
            sc, fc = int(r["success_count"]), int(r["fail_count"])
            tot = sc + fc
            if tot < min_runs:
                continue
            rate = sc / tot
            if rate >= min_rate and rate > best_score:
                best_score = rate
                best = dict(r)
                best["success_rate"] = round(rate, 3)
        return best

    # ---------- 7. Playbooks (Stage-1 Active Dreaming) ----------
    def upsert_playbook(
        self,
        lesson: str,
        scope_room: str = "*",
        scope_object: str = "*",
        scope_skill: str = "*",
        verified_params: dict[str, Any] | None = None,
    ) -> str:
        now = time.time()
        params_json = json.dumps(verified_params or {}, ensure_ascii=False)
        with self._lock:
            cur = self._conn.execute(
                "SELECT playbook_id, support_count FROM playbooks WHERE scope_room=? AND scope_object=? AND scope_skill=? AND lesson=?",
                (scope_room, scope_object, scope_skill, lesson),
            ).fetchone()
            if cur:
                self._conn.execute(
                    "UPDATE playbooks SET support_count=?, verified_params=?, updated_at=? WHERE playbook_id=?",
                    (int(cur["support_count"]) + 1, params_json, now, cur["playbook_id"]),
                )
                self._conn.commit()
                return str(cur["playbook_id"])
            pid = f"pb_{uuid.uuid4().hex[:8]}"
            self._conn.execute(
                "INSERT INTO playbooks (playbook_id, scope_room, scope_object, scope_skill, lesson, verified_params, support_count, updated_at) VALUES (?,?,?,?,?,?,1,?)",
                (pid, scope_room, scope_object, scope_skill, lesson, params_json, now),
            )
            self._conn.commit()
            return pid

    def recall_playbooks(self, limit: int = 8) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM playbooks ORDER BY support_count DESC, updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def build_prompt_summary(self, current_floor: str, robot_xy: tuple[float, float] | None = None) -> str:
        """Compact, evidence-labeled summary of VENOM memory for System 2 / System 1 context."""
        with self._lock:
            lines: list[str] = []
            objs = self.query_objects(robot_xy=robot_xy)[:10]
            if objs:
                lines.append("【物品空间记忆 (严格区分 视觉亲眼所见 vs 口头听说)】")
                for o in objs:
                    v_part = (
                        f"视觉确认@{o['visual_floor']}({o['visual_x']:.2f},{o['visual_y']:.2f},{o['visual_z']:.2f}, conf={o['visual_confidence']:.2f})"
                        if o.get("last_visual_ts")
                        else "无视觉目击"
                    )
                    claims = o.get("verbal_claims") or []
                    if len(claims) > 1:
                        c_items = []
                        for c in claims:
                            loc_hint = "/".join(p for p in (c.get("floor_hint"), c.get("room_hint")) if p)
                            loc_str = f"@{loc_hint}" if loc_hint else ""
                            c_items.append(f"{c.get('speaker', 'user')}{loc_str}: {c.get('note', '')}")
                        c_part = " | 口头断言(多人): " + "; ".join(c_items)
                    elif o.get("last_verbal_ts"):
                        c_part = f" | 口头断言({o['verbal_speaker']}): {o['verbal_note']}"
                    else:
                        c_part = ""
                    lines.append(f"  - {o['name']}: {v_part}{c_part}")
            persons = self.query_persons()[:5]
            if persons:
                lines.append("【人物记忆】")
                for p in persons:
                    tag = "已确认" if p["verified"] else f"推测conf={p['confidence']:.2f}"
                    loc = f"@{p['last_floor']}({p['last_x']:.2f},{p['last_y']:.2f})" if p.get("last_x") is not None else ""
                    app = f" 外貌:{p['appearance']}" if p.get("appearance") else ""
                    meta = p.get("metadata") or {}
                    tids = meta.get("track_id_history") or []
                    tid_str = f" track_ids={tids[-3:]}" if tids else ""
                    lines.append(f"  - {p['name']} ({tag}){loc}{app}{tid_str} {p['notes']}".rstrip())
            basket = self.get_basket()
            lines.append("【机背载物篮账本】" + (", ".join(f"{b['item_name']}x{b['quantity']}" for b in basket) if basket else "空"))
            facts = self.list_facts(limit=8)
            if facts:
                lines.append("【长期偏好与禁忌】")
                for f in facts:
                    lines.append(f"  - [{f['scope']}] {f['subject']}: {f['content']}")
            pbs = self.recall_playbooks(limit=5)
            if pbs:
                lines.append("【实测避坑 Playbook】")
                for pb in pbs:
                    lines.append(f"  - ({pb['scope_room']}/{pb['scope_object']}/{pb['scope_skill']}) {pb['lesson']}")
            return "\n".join(lines) if lines else "(记忆库为空)"
