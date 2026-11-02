from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class JobRow(Base):
    __tablename__ = "fluxtomo_jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)
    stage: Mapped[str] = mapped_column(String(120), default="queued")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )
    n_tips: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_sites: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_pairs: Mapped[int | None] = mapped_column(Integer, nullable=True)
    has_structure: Mapped[int] = mapped_column(Integer, default=0)
    config_json: Mapped[str] = mapped_column(Text, default="{}")
    work_dir: Mapped[str] = mapped_column(Text, nullable=False)
    fasta_path: Mapped[str] = mapped_column(Text, nullable=False)
    tree_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    pdb_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    h5_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    potts_json_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    structure_json_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)


class JobDatabase:
    def __init__(self, db_url: str) -> None:
        if db_url.startswith("sqlite:///"):
            db_file = Path(db_url.replace("sqlite:///", "", 1))
            db_file.parent.mkdir(parents=True, exist_ok=True)
        connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
        self.engine = create_engine(db_url, connect_args=connect_args, future=True)
        Base.metadata.create_all(self.engine)
        self._session_factory = sessionmaker(self.engine, expire_on_commit=False, class_=Session)

    def create_job(
        self,
        job_id: str,
        title: str,
        config_dict: dict[str, Any],
        work_dir: Path,
        fasta_path: Path,
        tree_path: Path | None,
        pdb_path: Path | None,
    ) -> JobRow:
        now = datetime.now(timezone.utc)
        row = JobRow(
            job_id=job_id,
            title=title,
            status="queued",
            stage="queued",
            progress=0.0,
            created_at=now,
            updated_at=now,
            has_structure=1 if pdb_path is not None else 0,
            config_json=json.dumps(config_dict),
            work_dir=str(work_dir),
            fasta_path=str(fasta_path),
            tree_path=str(tree_path) if tree_path else None,
            pdb_path=str(pdb_path) if pdb_path else None,
        )
        with self._session_factory() as sess:
            sess.add(row)
            sess.commit()
            sess.refresh(row)
            return row

    def update_progress(
        self, job_id: str, status: str, stage: str, progress: float
    ) -> None:
        with self._session_factory() as sess:
            row = sess.get(JobRow, job_id)
            if row is not None:
                row.status = status
                row.stage = stage
                row.progress = float(progress)
                row.updated_at = datetime.now(timezone.utc)
                sess.commit()

    def mark_completed(
        self,
        job_id: str,
        n_tips: int,
        n_sites: int,
        n_pairs: int,
        h5_path: Path,
        potts_json_path: Path | None,
        structure_json_path: Path | None,
    ) -> None:
        with self._session_factory() as sess:
            row = sess.get(JobRow, job_id)
            if row is not None:
                row.status = "completed"
                row.stage = "completed"
                row.progress = 1.0
                row.n_tips = n_tips
                row.n_sites = n_sites
                row.n_pairs = n_pairs
                row.h5_path = str(h5_path)
                row.potts_json_path = str(potts_json_path) if potts_json_path else None
                row.structure_json_path = str(structure_json_path) if structure_json_path else None
                row.has_structure = 1 if structure_json_path else 0
                row.updated_at = datetime.now(timezone.utc)
                sess.commit()

    def mark_failed(self, job_id: str, error_message: str) -> None:
        with self._session_factory() as sess:
            row = sess.get(JobRow, job_id)
            if row is not None:
                row.status = "failed"
                row.stage = "failed"
                row.error_message = error_message[:4000]
                row.updated_at = datetime.now(timezone.utc)
                sess.commit()

    def get_job(self, job_id: str) -> JobRow | None:
        with self._session_factory() as sess:
            return sess.get(JobRow, job_id)

    def list_jobs(self, limit: int = 50) -> list[JobRow]:
        with self._session_factory() as sess:
            stmt = select(JobRow).order_by(JobRow.created_at.desc()).limit(limit)
            return list(sess.scalars(stmt).all())

    def delete_job(self, job_id: str) -> bool:
        with self._session_factory() as sess:
            row = sess.get(JobRow, job_id)
            if row is None:
                return False
            sess.delete(row)
            sess.commit()
            return True

    def count_jobs(self) -> tuple[int, int]:
        with self._session_factory() as sess:
            all_rows = list(sess.scalars(select(JobRow)).all())
            active = sum(1 for r in all_rows if r.status in ("queued", "running"))
            return active, len(all_rows)
