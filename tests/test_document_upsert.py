import sqlite3
import sys
import types

import numpy as np
import pytest
from click.testing import CliRunner

from driftlens.cli import _build_term_centroids, app
from driftlens.db.session import Database, TermCentroid


def test_reingesting_unchanged_document_preserves_derived_data(tmp_path):
    db = Database(tmp_path / "driftlens.db")
    db.init_db()
    db.insert_document(doc_id="doc-1", text="climate policy", slice_key="2024")
    db.insert_embedding(doc_id="doc-1", vector=np.array([1.0, 0.0]))
    db.upsert_centroid(
        centroid=TermCentroid(
            term="climate",
            slice_key="2024",
            vector=np.array([1.0, 0.0]),
            dim=2,
            doc_count=1,
            model="test",
        )
    )

    db.insert_documents(
        [{"id": "doc-1", "text": "climate policy", "slice_key": "2024"}]
    )

    assert db.count_embeddings() == 1
    assert db.count_centroids() == 1


def test_changing_document_invalidates_embedding_and_centroids(tmp_path):
    db = Database(tmp_path / "driftlens.db")
    db.init_db()
    db.insert_document(doc_id="doc-1", text="climate policy", slice_key="2024")
    db.insert_embedding(doc_id="doc-1", vector=np.array([1.0, 0.0]))
    db.upsert_centroid(
        centroid=TermCentroid(
            term="climate",
            slice_key="2024",
            vector=np.array([1.0, 0.0]),
            dim=2,
            doc_count=1,
            model="test",
        )
    )

    db.insert_document(doc_id="doc-1", text="new policy", slice_key="2025")

    assert db.count_embeddings() == 0
    assert db.count_centroids() == 0


def _seed(db):
    db.init_db()
    db.insert_document(doc_id="doc-1", text="climate policy", slice_key="2024")
    db.insert_embedding("doc-1", np.array([1.0, 0.0]))
    db.upsert_centroid(
        centroid=TermCentroid("climate", "2024", np.array([1.0, 0.0]), 2, 1, "test")
    )


@pytest.mark.parametrize("bulk", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_document_write_rolls_back_on_invalidation_failure(tmp_path, bulk, explicit):
    db = Database(tmp_path / "test.db")
    _seed(db)
    db.conn.execute(
        "CREATE TRIGGER reject_centroid_delete BEFORE DELETE ON term_centroids "
        "BEGIN SELECT RAISE(ABORT, 'rejected'); END"
    )
    kwargs = {"conn": db.conn} if explicit else {}
    with pytest.raises(sqlite3.IntegrityError):
        if bulk:
            db.insert_documents(
                [{"id": "doc-1", "text": "changed"}, {"id": "doc-2", "text": "new"}],
                **kwargs,
            )
        else:
            db.insert_document("doc-1", "changed", **kwargs)
    assert db.get_document("doc-1").text == "climate policy"
    assert db.count_documents() == 1
    assert db.count_embeddings() == 1
    assert db.count_centroids() == 1


def test_caller_transaction_is_not_committed(tmp_path):
    db = Database(tmp_path / "test.db")
    _seed(db)
    conn = db.conn
    conn.execute("BEGIN IMMEDIATE")
    db.insert_documents([{"id": "doc-1", "text": "changed"}], conn=conn)
    assert conn.in_transaction
    conn.rollback()
    assert db.get_document("doc-1").text == "climate policy"
    assert db.count_embeddings() == db.count_centroids() == 1


@pytest.mark.parametrize("operation", ["insert", "delete"])
def test_embedding_mutation_respects_caller_rollback(tmp_path, operation):
    db = Database(tmp_path / "test.db")
    _seed(db)
    conn = db.conn
    conn.execute("BEGIN IMMEDIATE")
    if operation == "insert":
        db.insert_embedding("doc-1", np.array([0.0, 1.0]), conn=conn)
    else:
        db.delete_embedding("doc-1", conn=conn)
    assert conn.in_transaction
    conn.rollback()
    np.testing.assert_array_equal(db.fetch_embedding("doc-1"), [1.0, 0.0])
    assert db.count_centroids() == 1


@pytest.mark.parametrize("operation", ["insert", "upsert", "delete", "delete_document"])
@pytest.mark.parametrize("explicit", [False, True])
def test_mutations_invalidate_centroids_atomically(tmp_path, operation, explicit):
    db = Database(tmp_path / "test.db")
    _seed(db)
    conn = db.conn
    conn.execute(
        "CREATE TRIGGER reject_centroid_delete BEFORE DELETE ON term_centroids "
        "BEGIN SELECT RAISE(ABORT, 'rejected'); END"
    )
    kwargs = {"conn": conn} if explicit else {}

    def mutate():
        if operation in ("insert", "upsert"):
            getattr(db, operation + "_embedding")("doc-1", np.array([0.0, 1.0]), **kwargs)
        else:
            getattr(db, operation if operation == "delete_document" else "delete_embedding")(
                "doc-1", **kwargs
            )

    with pytest.raises(sqlite3.IntegrityError):
        mutate()
    np.testing.assert_array_equal(db.fetch_embedding("doc-1"), [1.0, 0.0])
    assert db.count_documents() == db.count_centroids() == 1
    conn.execute("DROP TRIGGER reject_centroid_delete")
    mutate()
    assert db.count_centroids() == 0


def test_document_comparison_holds_write_lock(tmp_path):
    path = tmp_path / "test.db"
    db = Database(path)
    _seed(db)
    other = Database(path, timeout=0)
    other_conn = other.conn
    observed = []

    def trace(sql):
        if sql.startswith("SELECT text, slice_key"):
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other_conn.execute("BEGIN IMMEDIATE")
            observed.append(True)

    db.conn.set_trace_callback(trace)
    try:
        db.insert_document("doc-1", "climate policy", slice_key="2024", conn=db.conn)
    finally:
        db.conn.set_trace_callback(None)
    assert observed
    assert db.count_embeddings() == db.count_centroids() == 1


def test_centroid_build_holds_lock_until_publication(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    db = Database(path)
    _seed(db)
    other = Database(path, timeout=0)
    other_conn = other.conn
    original = db.list_embeddings
    observed = []

    def list_embeddings(**kwargs):
        embeddings = original(**kwargs)
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            other_conn.execute("BEGIN IMMEDIATE")
        observed.append(True)
        return embeddings

    monkeypatch.setattr(db, "list_embeddings", list_embeddings)
    _build_term_centroids(db)
    assert observed
    other.insert_embedding("doc-1", np.array([0.0, 1.0]))
    assert db.count_centroids() == 0


def test_encoding_rejects_concurrently_changed_document(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    db = Database(path)
    _seed(db)

    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts, **kwargs):
            Database(path).insert_document("doc-1", "new text", slice_key="2024")
            return np.array([[1.0, 0.0]])

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=Model)
    )
    result = CliRunner().invoke(app, ["--db-path", str(path), "process-embeddings"])
    assert result.exit_code != 0
    assert "Documents changed during encoding" in result.output
    assert db.count_embeddings() == db.count_centroids() == 0
