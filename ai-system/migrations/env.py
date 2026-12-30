"""Alembic : migrations synchrones (psycopg), URL et schéma lus dans la configuration."""

import os

from alembic import context
from sqlalchemy import create_engine, text

from aiact.config import database_url, load_config


def sync_url() -> str:
    url = context.config.attributes.get("url") or database_url(load_config())
    return url.replace("postgresql://", "postgresql+psycopg://", 1)


def run() -> None:
    schema = context.config.attributes.get("schema") or os.environ.get("AIACT_DB_SCHEMA")
    engine = create_engine(sync_url())
    with engine.begin() as conn:
        if schema:
            conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
            conn.execute(text(f'SET search_path TO "{schema}"'))
        context.configure(connection=conn, version_table_schema=schema)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


run()
