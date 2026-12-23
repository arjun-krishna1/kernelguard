"""Stage 3: turn refs + classification into result tables.

Public, aggregate-only tables go to results/. Anything that names an unregistered package or
repository goes to private/ (git-ignored): together those names are a list of things to squat.
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb

R, P = Path("results"), Path("private")
AUDIT = P / "audit/classification_audit.csv"
BAD_DYNAMIC_SHA = "6728a6af7104"  # a loop over submodule names read as top-level modules
BAD_INSTALL_ROWS = ("analyze", "mi355", "per-kernel", "profile", "wb", "some-package")  # extractor false positives, read by hand


def main() -> None:
    R.mkdir(exist_ok=True); P.mkdir(exist_ok=True)
    con = duckdb.connect()
    con.execute("create view o as select * from 'data/corpus/occurrences.parquet'")
    con.execute(f"""create view r as select * from 'data/refs/refs.parquet'
                    where not (kind = 'install_spec' and name in {BAD_INSTALL_ROWS})
                      and not (kind = 'py_dynamic_import' and name <> 'triton' and code_sha like '{BAD_DYNAMIC_SHA}%')""")
    con.execute("create table c as select * from 'data/resolved/names_classified.parquet'")
    # Corrections from the independent audit (private because it lists unregistered names).
    if AUDIT.exists():
        con.execute(f"create table audit as select * from read_csv_auto('{AUDIT}')")
        con.execute("""update c set class = a.my_class, subclass = 'audit_override'
                       from audit a where a.kind = c.kind and a.name = c.name and not a.agree and a.my_class <> 'not_a_reference'""")
        con.execute("delete from c using audit a where a.kind = c.kind and a.name = c.name and a.my_class = 'not_a_reference'")
    else:
        print("warning: private audit file not found; classes are un-audited")
    # one class per (submission, reference); weak 'same_name_lacks_module' collisions are kept apart
    con.execute("""create table rc as
        select r.code_sha, r.kind, r.name, r.context, r.scope, r.guarded,
               case when c.class = 'collision' and c.subclass = 'same_name_lacks_module' then 'dist_name_as_import'
                    else c.class end as class, c.subclass
        from r join c using (kind, name)""")
    con.execute("create table sub as select code_sha, min(submission_time) t, bool_or(coalesce(passed, false)) passed from o group by 1")
    con.execute("create table su as select distinct source, code_sha, user_id from o")
    tot = con.execute("select count(distinct code_sha), count(distinct user_id) from su").fetchone()

    def flag(name: str, where: str, table: str = "rc") -> None:
        con.execute(f"create table f_{name} as select distinct code_sha from {table} where {where}")

    flag("collision_import", "kind = 'py_import' and class = 'collision'")
    flag("placeholder_import", "kind = 'py_import' and class = 'placeholder'")
    flag("phantom_import", "kind = 'py_import' and class = 'phantom'")
    flag("phantom_import_unguarded", "kind = 'py_import' and class = 'phantom' and scope = 'module' and not guarded")
    flag("probe_import", "kind = 'py_dynamic_import' and class in ('phantom', 'collision', 'placeholder')")
    flag("runtime_install", "kind in ('install_spec', 'install_vcs') and context = 'code'", "r")
    flag("install_unpinned", "kind = 'install_spec' and context = 'code' and detail not like '%==%'", "r")
    flag("install_collision_or_placeholder", "kind = 'install_spec' and context = 'code' and class in ('collision', 'placeholder')")
    flag("install_phantom", "kind = 'install_spec' and context = 'code' and class = 'phantom'")
    flag("third_party_index", "kind = 'install_index' and context = 'code'", "r")
    flag("runtime_fetch", "kind in ('shell_fetch', 'install_vcs') and context = 'code'", "r")
    flag("native_load_tmp", "kind = 'native_load' and context = 'code' and (name like '/tmp/%' or name like '/proc/%' or name like '/dev/shm/%')", "r")
    flag("subprocess", "kind = 'capability' and name in ('subprocess', 'os.system', 'os.popen')", "r")
    flag("network_call", "kind = 'capability' and name in ('urllib', 'requests', 'socket')", "r")
    flags = [x[0][2:] for x in con.execute("select table_name from information_schema.tables where table_name like 'f\\_%' escape '\\' order by 1").fetchall()]

    rows = []
    for f in flags:
        n, u, p, first, last = con.execute(f"""select count(distinct su.code_sha), count(distinct su.user_id),
            count(distinct case when sub.passed then su.code_sha end), min(sub.t)::date, max(sub.t)::date
            from f_{f} join su using (code_sha) join sub using (code_sha)""").fetchone()
        rows.append({"measure": f, "submissions": n, "pct_of_submissions": round(100 * n / tot[0], 3), "users": u,
                     "pct_of_users": round(100 * u / tot[1], 2), "passed_submissions": p, "first": str(first), "last": str(last)})
    import pandas as pd
    pd.DataFrame(rows).to_csv(R / "headline.csv", index=False)

    per = con.execute("select source, count(distinct code_sha) submissions, count(distinct user_id) users from su group by 1 order by 2 desc").df()
    for f in flags:
        d = con.execute(f"""select source, count(distinct su.code_sha) "{f}", count(distinct su.user_id) "{f}_users"
                            from f_{f} join su using (code_sha) group by 1""").df()
        per = per.merge(d, on="source", how="left").fillna(0)
    per[[c for c in per.columns if c != "source"]] = per[[c for c in per.columns if c != "source"]].astype(int)
    per.to_csv(R / "per_competition.csv", index=False)

    con.execute("""select kind, class, count(distinct name) names, count(distinct code_sha) submissions
                   from rc group by all order by kind, submissions desc""").df().to_csv(R / "class_by_kind.csv", index=False)

    # Names that ARE registered on PyPI by someone else: public registry facts, safe to list.
    con.execute("""select rc.kind, rc.name, rc.class, rc.subclass, c.expected_dist, c.pypi_first_upload, c.pypi_summary,
                          count(distinct rc.code_sha) submissions, count(distinct su.user_id) users,
                          count(distinct case when rc.scope = 'module' and not rc.guarded then rc.code_sha end) unguarded_at_import,
                          min(sub.t)::date first_use, max(sub.t)::date last_use,
                          count(distinct case when sub.t < try_cast(c.pypi_first_upload as timestamptz) then rc.code_sha end) submissions_before_pypi_registration
                   from rc join c using (kind, name) join su using (code_sha) join sub using (code_sha)
                   where rc.class in ('collision', 'placeholder')
                   group by all order by submissions desc""").df().to_csv(R / "registered_name_collisions.csv", index=False)

    con.execute("""select r.name as package, c.class, count(distinct r.code_sha) submissions, count(distinct su.user_id) users,
                          count(distinct case when sub.passed then r.code_sha end) passed_submissions,
                          count(distinct case when r.detail like '%==%' then r.code_sha end) pinned_submissions
                   from r join c using (kind, name) join su using (code_sha) join sub using (code_sha)
                   where r.kind = 'install_spec' and r.context = 'code' and c.class in ('real', 'env_provided', 'collision', 'placeholder')
                   group by all order by submissions desc""").df().to_csv(R / "runtime_installs_registered.csv", index=False)

    con.execute("""select r.kind, split_part(r.name, '/', 1) host, count(distinct r.code_sha) submissions, count(distinct su.user_id) users,
                          count(distinct case when sub.passed then r.code_sha end) passed_submissions
                   from r join su using (code_sha) join sub using (code_sha)
                   where r.kind in ('install_index', 'install_vcs', 'shell_fetch') and r.context = 'code'
                   group by all order by submissions desc""").df().to_csv(R / "fetch_hosts.csv", index=False)

    # private: unregistered names
    con.execute("""select rc.kind, rc.name, rc.class, rc.subclass, c.expected_dist, c.pypi_name_blocked_by, c.reviewed, c.evidence,
                          count(distinct rc.code_sha) submissions, count(distinct su.user_id) users,
                          count(distinct case when rc.scope = 'module' and not rc.guarded then rc.code_sha end) unguarded_at_import,
                          count(distinct case when sub.passed then rc.code_sha end) passed_submissions,
                          min(sub.t)::date first_use, max(sub.t)::date last_use, min(rc.code_sha) example_sha
                   from rc join c using (kind, name) join su using (code_sha) join sub using (code_sha)
                   where rc.class in ('phantom', 'unresolved')
                   group by all order by submissions desc""").df().to_csv(P / "unregistered_names.csv", index=False)

    if AUDIT.exists():
        con.execute("""select a.origin, count(distinct a.name) names, count(distinct rc.code_sha) submissions, count(distinct su.user_id) users,
                              count(distinct case when rc.scope = 'module' and not rc.guarded then rc.code_sha end) unguarded_at_import,
                              count(distinct case when sub.passed then rc.code_sha end) passed_submissions
                       from audit a join rc using (kind, name) join su using (code_sha) join sub using (code_sha)
                       where a.origin is not null and a.kind in ('py_import', 'py_dynamic_import')
                       group by 1 order by submissions desc""").df().to_csv(R / "unregistered_import_origins.csv", index=False)
        ag = con.execute("select class_under_audit as class, count(*) checked, count(*) filter (where agree) agreed from audit group by 1 order by 1").df()
        ag.to_csv(R / "audit_agreement.csv", index=False)

    kg = Path("data/kernelguard/results.parquet")
    if kg.exists():  # written by scripts/kernelguard_coverage.py
        con.execute(f"""select "set" as submission_set, count(*) submissions,
                               count(*) filter (where runtime_install_flag) install_rule,
                               count(*) filter (where should_filter) any_hard_rule,
                               count(*) filter (where error is not null) errors
                        from '{kg}' group by 1 order by 1""").df().to_csv(R / "kernelguard_coverage.csv", index=False)
        con.execute(f"""select strftime(min_t at time zone 'UTC', '%Y-%m') first_month, count(*) submissions,
                               count(*) filter (where f) install_rule
                        from (select k.code_sha, any_value(k.runtime_install_flag) f, min(o.submission_time) min_t
                              from '{kg}' k join o using (code_sha) where k."set" = 'A' group by 1)
                        group by 1 order by 1""").df().to_csv(R / "kernelguard_installs_by_month.csv", index=False)

    summary = {"unique_submissions": tot[0], "users": tot[1],
               "refs": con.execute("select count(*) from r").fetchone()[0],
               "names_classified": con.execute("select count(*) from c").fetchone()[0],
               "headline": rows}
    (R / "summary.json").write_text(json.dumps(summary, indent=1))
    print(pd.DataFrame(rows).to_string())
    print(per.T.to_string())


if __name__ == "__main__":
    main()
