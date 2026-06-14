"""
Database utilities for PostgreSQL + pgvector.
Handles connection pooling, embedding storage, and vector search.
"""

import json
from typing import List, Optional, Dict, Any

import numpy as np
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values
from pgvector.psycopg2 import register_vector
from loguru import logger

from src.utils.config import config


class DatabaseManager:
    """Manages PostgreSQL connections and provides vector search capabilities."""

    def __init__(self, database_url: Optional[str] = None):
        self.database_url = database_url or config.db.url
        self._conn = None

    @property
    def conn(self):
        """Lazy connection with pgvector extension registered."""
        if self._conn is None or self._conn.closed:
            self._conn = psycopg2.connect(self.database_url)
            register_vector(self._conn)
            logger.info("Connected to PostgreSQL with pgvector")
        return self._conn

    def close(self):
        """Close the database connection."""
        if self._conn and not self._conn.closed:
            self._conn.close()
            logger.info("Database connection closed")

    # ----- Chunk Operations -----

    def insert_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        """
        Insert document chunks with embeddings into the coding_guide_chunks table.

        Args:
            chunks: List of dicts with keys: chunk_text, item_number, item_name,
                    section_type, cross_references, chunking_strategy, embedding,
                    page_start, page_end, token_count, parent_chunk_id

        Returns:
            Number of chunks inserted.
        """
        if not chunks:
            return 0

        strategy = chunks[0]['chunking_strategy']

        with self.conn.cursor() as cur:
            insert_sql = """
                INSERT INTO coding_guide_chunks 
                    (chunk_text, item_number, item_name, section_type, 
                     parent_chunk_id, page_start, page_end, cross_references,
                     chunking_strategy, embedding, token_count)
                VALUES %s
                RETURNING id
            """

            if strategy == "hierarchical":
                # 1. Separate parents and children
                parents = []
                children = []
                parent_idx_to_db_id = {}

                for original_idx, chunk in enumerate(chunks):
                    # Check if section_type is parent or parent_chunk_id is None
                    if chunk.get("section_type") == "parent" or chunk.get("parent_chunk_id") is None:
                        parents.append((original_idx, chunk))
                    else:
                        children.append((original_idx, chunk))

                # 2. Insert parent chunks
                parent_values = []
                for _, chunk in parents:
                    parent_values.append((
                        chunk["chunk_text"],
                        chunk.get("item_number"),
                        chunk.get("item_name"),
                        chunk.get("section_type"),
                        None,
                        chunk.get("page_start"),
                        chunk.get("page_end"),
                        chunk.get("cross_references"),
                        chunk["chunking_strategy"],
                        np.array(chunk["embedding"]) if chunk.get("embedding") is not None else None,
                        chunk.get("token_count"),
                    ))

                parent_ids = execute_values(cur, insert_sql, parent_values, fetch=True)

                # Map parent list index to database ID
                for (orig_idx, _), db_id_row in zip(parents, parent_ids):
                    parent_idx_to_db_id[orig_idx] = db_id_row[0]

                # 3. Update children with database parent IDs and insert children
                child_values = []
                for _, chunk in children:
                    orig_parent_idx = chunk.get("parent_chunk_id")
                    db_parent_id = parent_idx_to_db_id.get(orig_parent_idx)

                    child_values.append((
                        chunk["chunk_text"],
                        chunk.get("item_number"),
                        chunk.get("item_name"),
                        chunk.get("section_type"),
                        db_parent_id,
                        chunk.get("page_start"),
                        chunk.get("page_end"),
                        chunk.get("cross_references"),
                        chunk["chunking_strategy"],
                        np.array(chunk["embedding"]) if chunk.get("embedding") is not None else None,
                        chunk.get("token_count"),
                    ))

                if child_values:
                    execute_values(cur, insert_sql, child_values, fetch=False)

                self.conn.commit()
                count = len(parents) + len(children)
                logger.info(f"Successfully inserted {count} hierarchical chunks sequentially")
                return count

            else:
                # Standard batch insert for non-hierarchical strategies
                values = []
                for chunk in chunks:
                    values.append((
                        chunk["chunk_text"],
                        chunk.get("item_number"),
                        chunk.get("item_name"),
                        chunk.get("section_type"),
                        chunk.get("parent_chunk_id"),
                        chunk.get("page_start"),
                        chunk.get("page_end"),
                        chunk.get("cross_references"),
                        chunk["chunking_strategy"],
                        np.array(chunk["embedding"]) if chunk.get("embedding") is not None else None,
                        chunk.get("token_count"),
                    ))
                result = execute_values(cur, insert_sql, values, fetch=True)
                self.conn.commit()
                count = len(result)
                logger.info(f"Inserted {count} chunks (strategy: {strategy})")
                return count

    def vector_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        chunking_strategy: Optional[str] = None,
        item_number: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Perform cosine similarity search over chunk embeddings.

        Args:
            query_embedding: Query vector (768-dim for nomic-embed-text).
            top_k: Number of results to return.
            chunking_strategy: Filter by chunking strategy (for experiments).
            item_number: Filter by specific NBI item number.

        Returns:
            List of matching chunks with metadata and similarity scores.
        """
        query_vec = np.array(query_embedding)

        where_clauses = []
        where_params = []

        if chunking_strategy:
            where_clauses.append("chunking_strategy = %s")
            where_params.append(chunking_strategy)
        if item_number:
            where_clauses.append("item_number = %s")
            where_params.append(item_number)

        where_sql = ""
        if where_clauses:
            where_sql = "WHERE " + " AND ".join(where_clauses)

        params = [query_vec] + where_params + [query_vec, top_k]

        sql = f"""
            SELECT 
                id, chunk_text, item_number, item_name, section_type,
                cross_references, chunking_strategy, page_start, page_end,
                token_count, parent_chunk_id,
                1 - (embedding <=> %s) AS similarity
            FROM coding_guide_chunks
            {where_sql}
            ORDER BY embedding <=> %s
            LIMIT %s
        """

        try:
            with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, params)
                results = cur.fetchall()
            return [dict(r) for r in results]
        except Exception as e:
            logger.error(f"Database error in vector_search: {e}. Rolling back transaction.")
            self.conn.rollback()
            raise e

    def get_parent_chunk(self, parent_chunk_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a parent chunk by ID (for hierarchical chunking)."""
        sql = """
            SELECT id, chunk_text, item_number, item_name, section_type,
                   cross_references, page_start, page_end, token_count
            FROM coding_guide_chunks
            WHERE id = %s
        """
        with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (parent_chunk_id,))
            result = cur.fetchone()
        return dict(result) if result else None

    def clear_chunks(self, chunking_strategy: Optional[str] = None):
        """Remove chunks, optionally filtered by strategy."""
        with self.conn.cursor() as cur:
            if chunking_strategy:
                cur.execute(
                    "DELETE FROM coding_guide_chunks WHERE chunking_strategy = %s",
                    (chunking_strategy,),
                )
            else:
                cur.execute("DELETE FROM coding_guide_chunks")
            self.conn.commit()
            logger.info(f"Cleared chunks (strategy={chunking_strategy or 'ALL'})")

    # ----- Bridge Data Operations -----

    def query_bridges(self, sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
        """
        Execute a read-only SQL query against the NBI bridges table.

        Args:
            sql: SQL query string (should be SELECT only).
            params: Query parameters for parameterized queries.

        Returns:
            List of result rows as dicts.
        """
        # Safety: only allow SELECT queries
        if not sql.strip().upper().startswith("SELECT"):
            raise ValueError("Only SELECT queries are permitted against bridge data")

        try:
            with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, params)
                results = cur.fetchall()
            return [dict(r) for r in results]
        except Exception as e:
            logger.error(f"Database error in query_bridges: {e}. Rolling back transaction.")
            self.conn.rollback()
            raise e

    def insert_bridges(self, bridges_df) -> int:
        """
        Bulk insert bridge records from a pandas DataFrame.

        Args:
            bridges_df: DataFrame with columns matching nbi_bridges table.

        Returns:
            Number of records inserted.
        """
        columns = bridges_df.columns.tolist()
        col_str = ", ".join(columns)
        placeholders = ", ".join(["%s"] * len(columns))

        insert_sql = f"INSERT INTO nbi_bridges ({col_str}) VALUES ({placeholders})"

        with self.conn.cursor() as cur:
            records = [tuple(row) for row in bridges_df.itertuples(index=False)]
            cur.executemany(insert_sql, records)
            self.conn.commit()
            count = len(records)
            logger.info(f"Inserted {count} bridge records")
            return count

    # ----- Compliance Flags -----

    def insert_flag(self, flag: Dict[str, Any]) -> int:
        """Insert a compliance flag and return its ID."""
        sql = """
            INSERT INTO compliance_flags 
                (bridge_id, structure_number, state_code, rule_name,
                 violated_items, severity, agent_reasoning, cited_sections,
                 experiment_id, chunking_strategy, model_name)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
        """
        try:
            with self.conn.cursor() as cur:
                cur.execute(sql, (
                    flag.get("bridge_id"),
                    flag["structure_number"],
                    flag.get("state_code"),
                    flag["rule_name"],
                    json.dumps(flag["violated_items"]),
                    flag.get("severity", "warning"),
                    flag.get("agent_reasoning"),
                    flag.get("cited_sections"),
                    flag.get("experiment_id"),
                    flag.get("chunking_strategy"),
                    flag.get("model_name"),
                ))
                flag_id = cur.fetchone()[0]
                self.conn.commit()
                return flag_id
        except Exception as e:
            logger.error(f"Database error in insert_flag: {e}. Rolling back transaction.")
            self.conn.rollback()
            raise e

    def get_flags(
        self,
        experiment_id: Optional[str] = None,
        structure_number: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve compliance flags with optional filtering."""
        where_clauses = []
        params = []

        if experiment_id:
            where_clauses.append("experiment_id = %s")
            params.append(experiment_id)
        if structure_number:
            where_clauses.append("structure_number = %s")
            params.append(structure_number)

        where_sql = ""
        if where_clauses:
            where_sql = "WHERE " + " AND ".join(where_clauses)

        sql = f"""
            SELECT * FROM compliance_flags {where_sql}
            ORDER BY flagged_at DESC
        """
        try:
            with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, params)
                results = cur.fetchall()
            return [dict(r) for r in results]
        except Exception as e:
            logger.error(f"Database error in get_flags: {e}. Rolling back transaction.")
            self.conn.rollback()
            raise e
