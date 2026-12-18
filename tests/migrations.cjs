// Run from backend/. This database lives entirely in memory.
const { PGlite } = require("@electric-sql/pglite");
const { vector } = require("@electric-sql/pglite-pgvector");
const fs = require("fs"),
  assert = require("assert/strict");
(async () => {
  const pg = await PGlite.create({ extensions: { vector } });
  await pg.exec(`create role anon; create role authenticated; create role service_role bypassrls;
create schema auth; create schema storage; create table auth.users(id uuid primary key);
create function auth.uid() returns uuid language sql as $$select current_setting('test.owner', true)::uuid$$;
create table storage.buckets(id text primary key,name text,public boolean);
create table storage.objects(bucket_id text,name text);
create function storage.foldername(text) returns text[] language sql as $$select string_to_array($1,'/')$$;`);
  await pg.exec(
    "grant usage on schema auth to authenticated, anon; alter default privileges in schema public grant select,insert,update,delete on tables to authenticated, anon;",
  );
  for (let f of fs.readdirSync("supabase/migrations").sort())
    await pg.exec(fs.readFileSync("supabase/migrations/" + f, "utf8"));
  const val = async (sql, args = []) =>
    Object.values((await pg.query(sql, args)).rows[0])[0];
  const id = await val("select gen_random_uuid()"),
    owner = await val(
      "insert into auth.users values(gen_random_uuid()) returning id",
    );
  await pg.exec("set role service_role");
  const ticket = () =>
    val(
      "select consume_ws_ticket($1, (extract(epoch from now())+60)::bigint)",
      [id],
    );
  assert.equal(await ticket(), true);
  assert.equal(await ticket(), false);
  const enqueue = (rec = null, sid = id) =>
    val("select enqueue_research($1,$2,$3,1,2,false)", [sid, owner, rec]);
  let rec = JSON.stringify({
    topic: "test",
    controls: {},
    uploaded_paper_ids: [],
  });
  let first = await enqueue(rec);
  const write = (job, status) =>
    val("select write_research($1,$2,$3,$4,'{}')", [id, owner, job, status]);
  assert.equal(await enqueue(), "conflict");
  assert.equal(await enqueue(rec, owner), "busy");
  await pg.query("select * from claim_research_job($1)", [first]);
  assert.equal(await write(first, "running"), true);
  await pg.exec("select recover_research()");
  assert.equal(await write(first, "cancelled"), true);
  assert.equal(await write(first, "complete"), false);
  let second = await enqueue();
  assert.notEqual(second, first);
  assert.equal(await write(first, "error"), false);
  await pg.exec(
    "update research_jobs set updated_at=now()-interval '10 minutes'; select recover_research()",
  );
  assert.equal(await val("select status from research_sessions"), "error");
  assert.equal(await enqueue(), "daily");
  assert.equal(
    await val(
      "select has_function_privilege('anon','increment_user_paper_count(uuid)','execute')",
    ),
    false,
  );
  assert.equal(
    await val(
      "select has_function_privilege('authenticated','consume_ws_ticket(uuid,bigint)','execute')",
    ),
    false,
  );
  const reserve = () =>
    val("select reserve_document($1,$2,'foo.pdf',15,1)", [id, owner]);
  assert.equal(await reserve(), true);
  assert.equal(await reserve(), false);
  assert.equal(await val("select detach_document($1,$2)", [id, id]), "missing");
  await pg.exec("update research_documents set status='ready'");
  assert.equal(
    await val("select detach_document($1,$2)", [id, owner]),
    "deleted",
  );
  assert.equal(
    await val("select reserve_document(gen_random_uuid(),$1,'next.pdf',15,1)", [
      owner,
    ]),
    true,
  );
  const third = await val(
    "select enqueue_research($1,$2,null,1,3,false)", [id, owner],
  );
  await pg.query("select * from claim_research_job($1)", [third]);
  assert.equal(await write(third, "running"), true);
  assert.equal(await write(third, "complete"), true);
  assert.equal(await write(third, "complete"), false);
  assert.equal(await val("select papers_generated from user_paper_quotas"), 1);
  await pg.exec("reset role; set role authenticated");
  await pg.query("select set_config('test.owner',$1,false)", [owner]);
  assert.equal(await val("select count(*)::int from research_sessions"), 1);
  assert.equal(
    await val("select has_table_privilege('research_sessions','UPDATE')"),
    false,
  );
  assert.equal(
    await val("select has_table_privilege('research_documents','INSERT')"),
    false,
  );
  await pg.query("select set_config('test.owner',$1,false)", [id]);
  assert.equal(await val("select count(*)::int from research_sessions"), 0);
  assert.equal(await val("select count(*)::int from research_documents"), 0);
  await pg.exec("reset role; set role anon");
  assert.equal(await val("select count(*)::int from research_sessions"), 0);
  console.log("SQL lifecycle and grants passed");
  await pg.close();
})().catch((e) => {
  console.log(e.message, e.detail, e.where, e.position);
  process.exitCode = 1;
});
