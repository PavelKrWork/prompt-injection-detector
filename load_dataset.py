import psycopg
from datasets import load_dataset

DSN = (
    "host=localhost port=5432 "
    "dbname=prompts user=detector password=detector"
)

dataset = load_dataset("deepset/prompt-injections")

with psycopg.connect(DSN) as conn:
    with conn.cursor() as cur:
        for split in ["test", "train"]:
            rows = [
                (row["text"], row["label"], split)
                for row in dataset[split]
            ]

            cur.executemany(
                """
                INSERT INTO prompts (text, label, split)
                VALUES (%s, %s, %s)
                ON CONFLICT (text) DO NOTHING
                """,
                rows
            )

        cur.execute("""
            SELECT split, label, COUNT(*)
            FROM prompts
            GROUP BY split, label
            ORDER BY split, label
        """)

        for row in cur.fetchall():
            print(row)