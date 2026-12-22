"""Question sets for the PostgreSQL corpus, written the way users ask (not copied from the docs).

``GOLD`` (Parts 2–6): question, the page that answers it, and an evidence phrase quoted verbatim from that
page. A chunk counts as correct only if it is on that page and contains the whole phrase.
``VI``: the same 30 questions in Vietnamese (technical terms kept as users type them).
``P1_QUESTIONS``: five questions with the pages that answer them, used in Part 1.
"""

from __future__ import annotations

import random

from rag_mcp_lab.corpus.pgdocs import Page

SUBSET = 260  # pages in the fixed subset used for embedding experiments
EXACT = {4, 7, 8, 9, 26, 27}  # GOLD questions that contain an exact docs keyword (jsonb, VACUUM FULL, BRIN, ...)

GOLD = [
    (
        "How do I make a standby server take over as the new primary?",
        "warm-standby-failover.html",
        "run pg_ctl promote or call pg_promote()",
    ),
    ("What is the biggest table PostgreSQL can store?", "limits.html", "32 TB"),
    (
        "How can I automatically kill queries that run for too long?",
        "runtime-config-client.html",
        "Abort any statement that takes more than the specified amount of time",
    ),
    (
        "How often does autovacuum wake up to check tables?",
        "runtime-config-vacuum.html",
        "Specifies the minimum delay between autovacuum runs",
    ),
    (
        "How is jsonb stored differently from json?",
        "datatype-json.html",
        "jsonb data is stored in a decomposed binary format",
    ),
    (
        "How can several workers take jobs from a queue table without waiting on each other?",
        "sql-select.html",
        "With SKIP LOCKED, any selected rows that cannot be immediately locked are skipped",
    ),
    (
        "What error do I get when two serializable transactions conflict?",
        "transaction-iso.html",
        "could not serialize access due to read/write dependencies among transactions",
    ),
    ("Why does VACUUM FULL block my application?", "sql-vacuum.html", "requires an ACCESS EXCLUSIVE lock"),
    ("What kind of table is a BRIN index good for?", "brin.html", "BRIN is designed for handling very large tables"),
    ("How do I generate a random UUID in SQL?", "functions-uuid.html", "gen_random_uuid"),
    (
        "How do I close sessions that sit idle inside an open transaction?",
        "runtime-config-client.html",
        "Terminate any session that has been idle (that is, waiting for a client query) within an open transaction",
    ),
    (
        "When does PostgreSQL move large values out of the table row?",
        "storage-toast.html",
        "TOAST_TUPLE_THRESHOLD bytes (normally 2 kB)",
    ),
    (
        "How much memory can a sort use before it spills to disk?",
        "runtime-config-resource.html",
        "Sets the base maximum amount of memory to be used by a query operation",
    ),
    (
        "How often does the server write a checkpoint?",
        "runtime-config-wal.html",
        "Maximum time between automatic WAL checkpoints",
    ),
    (
        "How many clients can be connected at the same time?",
        "runtime-config-connection.html",
        "Determines the maximum number of concurrent connections",
    ),
    (
        "How do I stop a statement from waiting forever for a lock?",
        "runtime-config-client.html",
        "while attempting to acquire a lock on a table, index, row, or other database object",
    ),
    (
        "How can I add an index to a busy table without blocking writes?",
        "sql-createindex.html",
        "build the index without taking any locks that prevent concurrent inserts, updates, or deletes",
    ),
    (
        "Which tool exports a single database to a file?",
        "app-pgdump.html",
        "pg_dump is a utility for exporting a PostgreSQL database",
    ),
    (
        "How can I find which queries take the most total time?",
        "pgstatstatements.html",
        "provides a means for tracking planning and execution statistics of all SQL statements",
    ),
    (
        "How do I see the real time spent in each step of a query plan?",
        "sql-explain.html",
        "Carry out the command and show actual run times",
    ),
    (
        "How do I limit which rows each user is allowed to see?",
        "ddl-rowsecurity.html",
        "which rows can be returned by normal queries",
    ),
    (
        "Why must old transaction IDs be frozen by vacuum?",
        "routine-vacuuming.html",
        "depend on being able to compare transaction ID (XID) numbers",
    ),
    (
        "How do I move to a new major version without dump and restore?",
        "pgupgrade.html",
        "pg_upgrade (formerly called pg_migrator) allows data stored in PostgreSQL data files to be upgraded",
    ),
    (
        "How do I copy changes of only some tables to another server?",
        "logical-replication.html",
        "Logical replication is a method of replicating data objects and their changes",
    ),
    (
        "How can my application get a message when something changes in the database?",
        "sql-notify.html",
        "The NOTIFY command sends a notification event",
    ),
    (
        "How does the planner skip partitions it does not need?",
        "ddl-partitioning.html",
        "Partition pruning is a query optimization technique",
    ),
    (
        "How much RAM should I give to shared_buffers?",
        "runtime-config-resource.html",
        "a reasonable starting value for shared_buffers is 25% of the memory",
    ),
    (
        "What does effective_cache_size change?",
        "runtime-config-query.html",
        "Sets the planner's assumption about the effective size of the disk cache",
    ),
    (
        "How do I log only the slow queries?",
        "runtime-config-logging.html",
        "Causes the duration of each completed statement to be logged if the statement ran for at least",
    ),
    (
        "How do I find which session is blocking another one?",
        "functions-info.html",
        "the sessions that are blocking the server process with the specified process ID from acquiring a lock",
    ),
]


VI = [
    "Làm sao để máy standby lên thay làm primary mới?",
    "Bảng lớn nhất PostgreSQL lưu được là bao nhiêu?",
    "Làm sao tự động huỷ các truy vấn chạy quá lâu?",
    "Autovacuum bao lâu thì thức dậy kiểm tra bảng một lần?",
    "jsonb được lưu khác json như thế nào?",
    "Làm sao để nhiều worker cùng lấy việc từ một bảng hàng đợi mà không phải chờ nhau?",
    "Hai transaction serializable xung đột thì báo lỗi gì?",
    "Vì sao VACUUM FULL làm ứng dụng của tôi bị chặn?",
    "Index BRIN hợp với loại bảng nào?",
    "Làm sao sinh một UUID ngẫu nhiên bằng SQL?",
    "Làm sao đóng các phiên đang mở transaction nhưng ngồi không?",
    "Khi nào PostgreSQL chuyển giá trị lớn ra khỏi dòng của bảng?",
    "Một phép sắp xếp được dùng bao nhiêu bộ nhớ trước khi tràn xuống đĩa?",
    "Server ghi checkpoint bao lâu một lần?",
    "Tối đa bao nhiêu client kết nối cùng lúc?",
    "Làm sao để câu lệnh không chờ khoá mãi mãi?",
    "Làm sao thêm index vào bảng đang bận mà không chặn ghi?",
    "Công cụ nào xuất một database ra file?",
    "Làm sao biết truy vấn nào tốn tổng thời gian nhiều nhất?",
    "Làm sao xem thời gian thật của từng bước trong kế hoạch truy vấn?",
    "Làm sao giới hạn những dòng mà mỗi người dùng được xem?",
    "Vì sao vacuum phải đóng băng (freeze) các transaction ID cũ?",
    "Làm sao lên phiên bản chính mới mà không cần dump rồi restore?",
    "Làm sao sao chép thay đổi của chỉ một vài bảng sang server khác?",
    "Làm sao để ứng dụng nhận thông báo khi dữ liệu trong database thay đổi?",
    "Planner bỏ qua các partition không cần đến bằng cách nào?",
    "Nên cấp bao nhiêu RAM cho shared_buffers?",
    "effective_cache_size thay đổi điều gì?",
    "Làm sao chỉ ghi log các truy vấn chậm?",
    "Làm sao tìm phiên nào đang chặn phiên khác?",
]


P1_QUESTIONS = [
    (
        "How can I stop a query that has been running for too long?",
        ["functions-admin.html", "runtime-config-client.html"],
    ),
    ("How do I back up just one database?", ["backup-dump.html", "app-pgdump.html"]),
    ("Why does my table keep getting bigger after lots of updates?", ["routine-vacuuming.html", "sql-vacuum.html"]),
    (
        "How do I make a standby server take over when the primary dies?",
        ["warm-standby-failover.html", "warm-standby.html"],
    ),
    ("What is the largest table PostgreSQL can store?", ["limits.html"]),
]

assert len(VI) == len(GOLD)


def subset_pages(pages: list[Page], size: int = SUBSET) -> list[Page]:
    """Pick the fixed subset: every page with an answer, every runtime-config page, then random pages (seed 0).

    Pass pages parsed with ``paragraphs=True``. The result is sorted by file name.
    """
    byfile = {pg["file"]: pg for pg in pages}
    gold = sorted({f for _, f, _ in GOLD})
    rest = sorted(p for p in byfile if p not in gold)
    pick = gold + sorted(p for p in rest if p.startswith("runtime-config"))
    others = [p for p in rest if p not in pick]
    random.Random(0).shuffle(others)
    pick += others[: size - len(pick)]
    return [byfile[p] for p in sorted(pick)]
