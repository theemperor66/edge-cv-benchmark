"""
SQLite database for storing and querying object detections.
"""

import sqlite3
import time
import os
import struct
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional, Tuple, Generator
from pathlib import Path
import json

# Try to import sqlite_vec for vector search support
try:
    import sqlite_vec
    import pysqlite3 as sqlite3 # Prefer pysqlite3 if available for extension support
    SQLITE_VEC_AVAILABLE = True
except ImportError:
    try:
        import sqlite_vec
        SQLITE_VEC_AVAILABLE = True
    except ImportError:
        SQLITE_VEC_AVAILABLE = False

def serialize_f32(vector: List[float]) -> bytes:
    """Serializes a list of floats into a raw bytes object (little-endian)."""
    return struct.pack(f'{len(vector)}f', *vector)


@dataclass
class DetectionRecord:
    """Detection record for database storage."""
    id: Optional[int] = None
    timestamp: float = 0.0  # Unix timestamp
    model_name: str = ""
    variant: str = ""
    image_id: str = ""
    class_id: int = 0
    class_name: str = ""
    confidence: float = 0.0
    bbox_x1: float = 0.0
    bbox_y1: float = 0.0
    bbox_x2: float = 0.0
    bbox_y2: float = 0.0
    embedding_blob: Optional[bytes] = None  # For semantic search
    
    def to_tuple(self) -> tuple:
        """Convert to tuple for insertion (without id)."""
        return (
            self.timestamp,
            self.model_name,
            self.variant,
            self.image_id,
            self.class_id,
            self.class_name,
            self.confidence,
            self.bbox_x1,
            self.bbox_y1,
            self.bbox_x2,
            self.bbox_y2,
            self.embedding_blob,
        )
    
    @classmethod
    def from_row(cls, row: tuple) -> 'DetectionRecord':
        """Create from database row."""
        return cls(
            id=row[0],
            timestamp=row[1],
            model_name=row[2],
            variant=row[3],
            image_id=row[4],
            class_id=row[5],
            class_name=row[6],
            confidence=row[7],
            bbox_x1=row[8],
            bbox_y1=row[9],
            bbox_x2=row[10],
            bbox_y2=row[11],
            embedding_blob=row[12] if len(row) > 12 else None,
        )


class DetectionDatabase:
    """
    SQLite database for detection storage and retrieval.
    
    Schema:
        - detections table: stores all detection records
        - indices: (class_id, timestamp), (timestamp), (model_name, variant)
    """
    
    CREATE_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS detections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp REAL NOT NULL,
        model_name TEXT NOT NULL,
        variant TEXT NOT NULL,
        image_id TEXT,
        class_id INTEGER NOT NULL,
        class_name TEXT NOT NULL,
        confidence REAL NOT NULL,
        bbox_x1 REAL NOT NULL,
        bbox_y1 REAL NOT NULL,
        bbox_x2 REAL NOT NULL,
        bbox_y2 REAL NOT NULL,
        embedding_blob BLOB
    )
    """
    
    CREATE_INDICES_SQL = [
        "CREATE INDEX IF NOT EXISTS idx_class_timestamp ON detections(class_id, timestamp)",
        "CREATE INDEX IF NOT EXISTS idx_timestamp ON detections(timestamp)",
        "CREATE INDEX IF NOT EXISTS idx_model ON detections(model_name, variant)",
        "CREATE INDEX IF NOT EXISTS idx_class_name ON detections(class_name)",
    ]
    
    def __init__(self, db_path: str, create_indices: bool = True, vector_dim: Optional[int] = None):
        """
        Initialize database connection.
        
        Args:
            db_path: Path to SQLite database file.
            create_indices: Whether to create indices (affects insert performance).
            vector_dim: Dimension of embeddings. If provided and sqlite-vec is available, vector search is enabled.
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.vector_dim = vector_dim
        
        self.conn = sqlite3.connect(str(self.db_path))
        
        # Load vector extension if requested and available
        self.has_vector_support = False
        if self.vector_dim and SQLITE_VEC_AVAILABLE:
            try:
                # Some sqlite3 builds don't support load_extension
                if hasattr(self.conn, 'enable_load_extension'):
                    self.conn.enable_load_extension(True)
                    sqlite_vec.load(self.conn)
                    self.conn.enable_load_extension(False)
                    self.has_vector_support = True
            except Exception as e:
                print(f"Warning: Failed to load sqlite-vec extension: {e}")

        self.cursor = self.conn.cursor()
        
        # Create table
        self.cursor.execute(self.CREATE_TABLE_SQL)
        
        # Create vector table if enabled
        if self.has_vector_support:
            self.cursor.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_items USING vec0(embedding float[{self.vector_dim}])")
        
        # Optionally create indices
        if create_indices:
            for sql in self.CREATE_INDICES_SQL:
                self.cursor.execute(sql)
        
        self.conn.commit()
        self._has_indices = create_indices
    
    def insert(self, record: DetectionRecord) -> int:
        """Insert a single detection record."""
        self.cursor.execute(
            """INSERT INTO detections 
               (timestamp, model_name, variant, image_id, class_id, class_name, 
                confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2, embedding_blob)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            record.to_tuple()
        )
        row_id = self.cursor.lastrowid
        
        # Insert into vector table if supported and embedding is present
        if self.has_vector_support and record.embedding_blob:
            # Note: embedding_blob in record is expected to be bytes. 
            # If it's a list/array, it should be serialized before being put in record, 
            # or we handle it here. detection_db.py seems to assume it's already BLOB (bytes).
            self.cursor.execute(
                "INSERT INTO vec_items(rowid, embedding) VALUES (?, ?)",
                (row_id, record.embedding_blob)
            )
            
        self.conn.commit()
        return row_id
    
    def insert_batch(self, records: List[DetectionRecord]) -> int:
        """
        Insert multiple records in a single transaction.
        Returns number of inserted records.
        """
        if not records:
            return 0
            
        # If no vector support, use the fast path
        if not self.has_vector_support:
            self.cursor.executemany(
                """INSERT INTO detections 
                   (timestamp, model_name, variant, image_id, class_id, class_name, 
                    confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2, embedding_blob)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [r.to_tuple() for r in records]
            )
            self.conn.commit()
            return len(records)
        
        # With vector support, we need to maintain rowid alignment.
        # Safest way is to insert one by one in a transaction to get the rowid.
        try:
            # Explicit transaction is already active via Python's sqlite3 default behavior (needs commit),
            # but let's be sure we don't commit until the end.
            for record in records:
                self.cursor.execute(
                    """INSERT INTO detections 
                       (timestamp, model_name, variant, image_id, class_id, class_name, 
                        confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2, embedding_blob)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    record.to_tuple()
                )
                row_id = self.cursor.lastrowid
                
                if record.embedding_blob:
                    self.cursor.execute(
                        "INSERT INTO vec_items(rowid, embedding) VALUES (?, ?)",
                        (row_id, record.embedding_blob)
                    )
            self.conn.commit()
            return len(records)
        except Exception as e:
            self.conn.rollback()
            raise e

    def query_similar(
        self,
        query_vector: bytes,
        k: int = 10,
        class_name: Optional[str] = None
    ) -> List[Tuple[DetectionRecord, float]]:
        """
        Search for similar detections using vector search.
        
        Args:
            query_vector: Serialized float32 vector bytes.
            k: Number of nearest neighbors to return.
            class_name: Optional filter by class name.
            
        Returns:
            List of (DetectionRecord, distance) tuples.
        """
        if not self.has_vector_support:
            raise RuntimeError("Vector support not enabled or sqlite-vec not loaded.")
            
        # KNN Search
        # We can JOIN with detections table to filter/fetch metadata
        # Note: 'distance' is returned by sqlite-vec
        
        if class_name:
            # Filtered search (Pre-filter or Post-filter? sqlite-vec 0.1.x is simple)
            # For now, let's do a JOIN. 
            # Note: sqlite-vec v0.1.x typically supports "rowid IN (...)" for pre-filtering 
            # or we just select top K from vec_items and join. 
            # If we need strict filtering, we might need to fetch more than K and filter in python 
            # or use a subquery if supported.
            # Let's try the standard JOIN approach.
            sql = f"""
                SELECT d.*, v.distance
                FROM vec_items v
                JOIN detections d ON v.rowid = d.id
                WHERE v.embedding MATCH ? AND k = ? AND d.class_name = ?
                ORDER BY v.distance
            """
            params = (query_vector, k, class_name)
        else:
            sql = f"""
                SELECT d.*, v.distance
                FROM vec_items v
                JOIN detections d ON v.rowid = d.id
                WHERE v.embedding MATCH ? AND k = ?
                ORDER BY v.distance
            """
            params = (query_vector, k)
            
        self.cursor.execute(sql, params)
        results = []
        for row in self.cursor.fetchall():
            # row structure: 0..12 are DetectionRecord fields (13 fields total in table usually? 
            # DetectionRecord.from_row expects tuple of fields)
            # Schema has 13 columns (id + 12 fields).
            # d.* returns all columns.
            # v.distance is the last one.
            
            # DetectionRecord.from_row expects:
            # id, timestamp, model, variant, image_id, class_id, class_name, conf, x1, y1, x2, y2, embedding
            
            # The query returns: id(0), timestamp(1), ..., embedding_blob(12), distance(13)
            rec = DetectionRecord.from_row(row[:13]) 
            dist = row[13]
            results.append((rec, dist))
            
        return results
    
    def insert_from_detection(
        self,
        detection,  # Detection object from models.base
        model_name: str,
        variant: str,
        image_id: str = "",
        timestamp: Optional[float] = None
    ) -> int:
        """Insert a Detection object from the model output."""
        if timestamp is None:
            timestamp = time.time()
        
        record = DetectionRecord(
            timestamp=timestamp,
            model_name=model_name,
            variant=variant,
            image_id=image_id,
            class_id=detection.class_id,
            class_name=detection.class_name,
            confidence=detection.confidence,
            bbox_x1=detection.bbox[0],
            bbox_y1=detection.bbox[1],
            bbox_x2=detection.bbox[2],
            bbox_y2=detection.bbox[3],
        )
        return self.insert(record)
    
    def query_by_time_window(
        self,
        start_time: float,
        end_time: float
    ) -> List[DetectionRecord]:
        """Query detections within a time window."""
        self.cursor.execute(
            "SELECT * FROM detections WHERE timestamp BETWEEN ? AND ? ORDER BY timestamp",
            (start_time, end_time)
        )
        return [DetectionRecord.from_row(row) for row in self.cursor.fetchall()]
    
    def query_by_class(
        self,
        class_name: str,
        limit: Optional[int] = None
    ) -> List[DetectionRecord]:
        """Query detections by class name."""
        sql = "SELECT * FROM detections WHERE class_name = ? ORDER BY timestamp DESC"
        if limit:
            sql += f" LIMIT {limit}"
        self.cursor.execute(sql, (class_name,))
        return [DetectionRecord.from_row(row) for row in self.cursor.fetchall()]
    
    def query_by_class_id(
        self,
        class_id: int,
        limit: Optional[int] = None
    ) -> List[DetectionRecord]:
        """Query detections by class ID."""
        sql = "SELECT * FROM detections WHERE class_id = ? ORDER BY timestamp DESC"
        if limit:
            sql += f" LIMIT {limit}"
        self.cursor.execute(sql, (class_id,))
        return [DetectionRecord.from_row(row) for row in self.cursor.fetchall()]
    
    def query_recent(
        self,
        minutes: float = 5.0,
        class_name: Optional[str] = None
    ) -> List[DetectionRecord]:
        """Query recent detections (last N minutes)."""
        cutoff = time.time() - (minutes * 60)
        
        if class_name:
            self.cursor.execute(
                "SELECT * FROM detections WHERE timestamp > ? AND class_name = ? ORDER BY timestamp DESC",
                (cutoff, class_name)
            )
        else:
            self.cursor.execute(
                "SELECT * FROM detections WHERE timestamp > ? ORDER BY timestamp DESC",
                (cutoff,)
            )
        return [DetectionRecord.from_row(row) for row in self.cursor.fetchall()]
    
    def query_combined(
        self,
        class_name: str,
        start_time: float,
        end_time: float
    ) -> List[DetectionRecord]:
        """Query by class and time window (combined filter)."""
        self.cursor.execute(
            """SELECT * FROM detections 
               WHERE class_name = ? AND timestamp BETWEEN ? AND ?
               ORDER BY timestamp DESC""",
            (class_name, start_time, end_time)
        )
        return [DetectionRecord.from_row(row) for row in self.cursor.fetchall()]
    
    def count_all(self) -> int:
        """Get total number of detections."""
        self.cursor.execute("SELECT COUNT(*) FROM detections")
        return self.cursor.fetchone()[0]
    
    def count_by_class(self) -> dict:
        """Get detection counts grouped by class."""
        self.cursor.execute(
            "SELECT class_name, COUNT(*) FROM detections GROUP BY class_name ORDER BY COUNT(*) DESC"
        )
        return dict(self.cursor.fetchall())
    
    def get_db_size_mb(self) -> float:
        """Get database file size in MB."""
        if self.db_path.exists():
            return self.db_path.stat().st_size / (1024 * 1024)
        return 0.0
    
    def clear(self) -> None:
        """Delete all records."""
        self.cursor.execute("DELETE FROM detections")
        self.conn.commit()
        # Vacuum to reclaim space
        self.cursor.execute("VACUUM")
    
    def add_indices(self) -> None:
        """Add indices if not already present."""
        for sql in self.CREATE_INDICES_SQL:
            self.cursor.execute(sql)
        self.conn.commit()
        self._has_indices = True
    
    def drop_indices(self) -> None:
        """Drop all indices (for insert performance testing)."""
        self.cursor.execute("DROP INDEX IF EXISTS idx_class_timestamp")
        self.cursor.execute("DROP INDEX IF EXISTS idx_timestamp")
        self.cursor.execute("DROP INDEX IF EXISTS idx_model")
        self.cursor.execute("DROP INDEX IF EXISTS idx_class_name")
        self.conn.commit()
        self._has_indices = False
    
    def close(self) -> None:
        """Close database connection."""
        self.conn.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def generate_synthetic_detections(
    n: int,
    model_name: str = "yolov8n",
    variant: str = "fp32",
    num_classes: int = 80,
    start_timestamp: Optional[float] = None
) -> Generator[DetectionRecord, None, None]:
    """
    Generate synthetic detection records for benchmarking.
    
    Args:
        n: Number of detections to generate.
        model_name: Model name to use.
        variant: Model variant.
        num_classes: Number of different classes.
        start_timestamp: Starting timestamp (defaults to now).
    
    Yields:
        DetectionRecord objects.
    """
    import random
    from ..models.base import COCO_CLASSES
    
    if start_timestamp is None:
        start_timestamp = time.time() - (n * 0.1)  # Spread over past
    
    class_names = COCO_CLASSES[:num_classes]
    
    for i in range(n):
        class_id = random.randint(0, num_classes - 1)
        
        # Random bounding box
        x1 = random.uniform(0, 0.7)
        y1 = random.uniform(0, 0.7)
        x2 = x1 + random.uniform(0.1, 0.3)
        y2 = y1 + random.uniform(0.1, 0.3)
        
        yield DetectionRecord(
            timestamp=start_timestamp + (i * 0.1),
            model_name=model_name,
            variant=variant,
            image_id=f"img_{i:06d}",
            class_id=class_id,
            class_name=class_names[class_id],
            confidence=random.uniform(0.25, 0.99),
            bbox_x1=x1,
            bbox_y1=y1,
            bbox_x2=x2,
            bbox_y2=y2,
        )


def benchmark_insert_performance(
    db: DetectionDatabase,
    n_records: int = 50000,
    batch_size: int = 1000
) -> dict:
    """
    Benchmark database insert performance.
    
    Returns:
        Dictionary with timing metrics.
    """
    records = list(generate_synthetic_detections(n_records))
    
    # Clear database first
    db.clear()
    
    # Batch insert
    start_time = time.time()
    total_inserted = 0
    
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        db.insert_batch(batch)
        total_inserted += len(batch)
    
    end_time = time.time()
    duration = end_time - start_time
    
    return {
        'num_records': n_records,
        'batch_size': batch_size,
        'duration_sec': duration,
        'inserts_per_sec': n_records / duration,
        'db_size_mb': db.get_db_size_mb(),
        'has_indices': db._has_indices,
    }
