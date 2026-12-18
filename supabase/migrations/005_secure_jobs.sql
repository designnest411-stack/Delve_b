-- Apply after 004, with the old worker stopped. All application writes use the API.
begin;
grant select, insert, update, delete on public.research_sessions, public.research_jobs,
  public.research_documents, public.document_chunks, public.llm_usage to service_role;
grant select on public.user_paper_quotas to service_role;
grant execute on function public.match_document_chunks(uuid,uuid[],vector,integer) to service_role;
revoke insert, update, delete, truncate on public.research_sessions, public.research_documents,
  public.document_chunks, public.research_jobs, public.user_paper_quotas, public.llm_usage
  from public, anon, authenticated;
revoke execute on function public.increment_user_paper_count(uuid),
  public.check_user_quota(uuid), public.track_completed_paper(),
  public.claim_research_job(uuid), public.match_document_chunks(uuid,uuid[],vector,integer)
  from public, anon, authenticated;
drop policy if exists "users upload own Delve files" on storage.objects;
drop policy if exists "users delete own Delve files" on storage.objects;

create table if not exists public.used_ws_tickets (
  nonce uuid primary key, expires_at timestamptz not null
);
alter table public.used_ws_tickets enable row level security;
create index if not exists used_ws_expiry on public.used_ws_tickets(expires_at);
create or replace function public.consume_ws_ticket(p_nonce uuid, p_exp bigint)
returns boolean language plpgsql set search_path = public as $$
begin
  delete from used_ws_tickets where expires_at <= now();
  insert into used_ws_tickets select p_nonce, to_timestamp(p_exp)
    where to_timestamp(p_exp) > now() on conflict do nothing;
  return found;
end;
$$;

alter table public.research_sessions add column if not exists attempt_id uuid;
alter table public.research_sessions add column if not exists checkpoint jsonb;

-- Keep the rolling start count independent of session deletion.
create table if not exists public.research_starts (
  id uuid primary key, owner_id uuid not null references auth.users(id) on delete cascade,
  created_at timestamptz not null default now()
);
alter table public.research_starts enable row level security;
create index if not exists research_starts_owner on public.research_starts(owner_id, created_at);
insert into public.research_starts
  select id, owner_id, created_at from public.research_jobs
  where created_at > now() - interval '24 hours' on conflict do nothing;

create or replace function public.enqueue_research(
  p_id uuid, p_owner uuid, p_record jsonb, p_parallel int, p_daily int, p_resume boolean
) returns text language plpgsql set search_path = public as $$
declare attempt uuid := gen_random_uuid();
        docs jsonb;
begin
  perform pg_advisory_xact_lock(hashtextextended(p_owner::text, 0));
  if p_record is null then
    select uploaded_paper_ids into docs from research_sessions
      where id=p_id and owner_id=p_owner and status in ('error','cancelled') for update;
    if not found then return 'conflict'; end if;
  else
    docs := p_record->'uploaded_paper_ids';
  end if;
  if exists (
    select 1 from jsonb_array_elements_text(docs) as ids(doc_id)
    where not exists (select 1 from research_documents d where d.id=doc_id::uuid
                      and d.owner_id=p_owner and d.status='ready')
  ) then return 'documents'; end if;
  if (select count(*) from research_jobs where owner_id=p_owner and status in ('queued','running')) >= p_parallel
    then return 'busy'; end if;
  if (select count(*) from research_starts where owner_id=p_owner and created_at>now()-interval '24 hours') >= p_daily
    then return 'daily'; end if;
  if p_record is null then
    update research_sessions set status='queued', current_step='queued', error=null, timeline='[]',
      metrics='{}', result='{}', checkpoint=case when p_resume then checkpoint end,
      started_at=now(), finished_at=null, updated_at=now(), attempt_id=attempt where id=p_id;
  else
    insert into research_sessions(id,owner_id,topic,controls,uploaded_paper_ids,status,current_step,started_at,attempt_id)
      values (p_id,p_owner,p_record->>'topic',p_record->'controls',docs,'queued','queued',now(),attempt);
  end if;
  insert into research_jobs(id,session_id,owner_id) values (attempt,p_id,p_owner);
  insert into research_starts(id,owner_id) values(attempt,p_owner);
  return attempt::text;
end;
$$;

-- Session row is always locked before its job. A stale attempt cannot revive a cancelled session.
create or replace function public.write_research(
  p_id uuid, p_owner uuid, p_attempt uuid, p_status text, p_data jsonb
) returns boolean language plpgsql set search_path = public as $$
declare terminal boolean := p_status in ('complete','error','cancelled');
begin
  perform 1 from research_sessions where id=p_id and owner_id=p_owner and attempt_id=p_attempt
    and status in ('queued','running') for update;
  if not found then return false; end if;
  update research_jobs set status=p_status, updated_at=now(),
    completed_at=case when terminal then now() end, error=p_data->>'error'
    where id=p_attempt and owner_id=p_owner and session_id=p_id
      and (status='running' or (status='queued' and p_status='cancelled'));
  if not found then return false; end if;
  if p_data is not null or terminal then
    update research_sessions set status=p_status, updated_at=now(),
      current_step=case when terminal then p_status else coalesce(p_data->>'current_step',current_step) end,
      timeline=coalesce(p_data->'timeline',timeline), metrics=coalesce(p_data->'metrics',metrics),
      result=coalesce(p_data->'result',result), error=p_data->>'error',
      checkpoint=case when p_status='complete' then null else coalesce(p_data->'checkpoint',checkpoint) end,
      finished_at=case when terminal then now() end where id=p_id;
  end if;
  return true;
end;
$$;

create or replace function public.recover_research()
returns void language plpgsql set search_path = public as $$
declare s record;
begin
  delete from research_starts where created_at < now()-interval '24 hours';
  for s in select id,attempt_id from research_sessions where status in ('queued','running')
    and not exists (select 1 from research_jobs j where j.id=attempt_id
                    and j.status in ('queued','running') and j.updated_at>now()-interval '3 minutes')
    for update skip locked
  loop
    update research_sessions set status='error',current_step='error',finished_at=now(),updated_at=now(),
      error='Worker interrupted. Retry the research.' where id=s.id;
  end loop;
  update research_jobs j set status='error',completed_at=now(),updated_at=now(),error='Worker interrupted'
    where status in ('queued','running') and not exists
      (select 1 from research_sessions live where live.attempt_id=j.id and live.status in ('queued','running'));
end;
$$;

grant all on public.used_ws_tickets, public.research_starts to service_role;
revoke all on public.used_ws_tickets, public.research_starts from public, anon, authenticated;
revoke all on function public.consume_ws_ticket(uuid,bigint),
  public.enqueue_research(uuid,uuid,jsonb,int,int,boolean),
  public.write_research(uuid,uuid,uuid,text,jsonb), public.recover_research()
  from public, anon, authenticated;
grant execute on function public.consume_ws_ticket(uuid,bigint),
  public.enqueue_research(uuid,uuid,jsonb,int,int,boolean),
  public.write_research(uuid,uuid,uuid,text,jsonb), public.recover_research()
  to service_role;
commit;
